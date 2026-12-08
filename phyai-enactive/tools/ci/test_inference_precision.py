from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from enactive.runtime.inference.common.precision import InferencePrecision, InferenceRuntime


def _tiny_checkpoint(path: Path, dtype: torch.dtype) -> Path:
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig
    from enactive.modeling.models.tiny.model import EnactiveTiny

    config = EnactiveTinyConfig(
        action_dim=4,
        action_horizon=4,
        prompt_path=str(Path(__file__).resolve().parents[2] / "scripts/configs/prompts/cot_current4view_only.py"),
        visual_memory={"type": "native", "history": {
            "num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"},
        }},
    )
    EnactiveTiny(config).to(dtype=dtype).save_pretrained(path)
    stats = {"min": [-1.0] * 4, "max": [1.0] * 4, "q01": [-1.0] * 4, "q99": [1.0] * 4}
    write_policy_export_contract(
        path, artifact_stage="initialization", action_horizon=4,
        runtime={"online_policy_contract": "navigation"},
        metadata_payload={"drone": {"statistics": {"state": {"drone": stats}, "action": {"delta_pose": stats}}}},
    )
    finalize_policy_checkpoint(path, purpose="load")
    return path


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind", ["parameter", "frozen_parameter", "buffer"])
def test_fp32_rejects_low_precision_tensors_without_mutation(dtype, kind):
    model = torch.nn.Linear(4, 4)
    low = torch.ones(4, dtype=dtype)
    if kind == "buffer":
        model.register_buffer("low", low)
    else:
        model.register_parameter("low", torch.nn.Parameter(low, requires_grad=kind == "parameter"))
    before = {name: (tensor.data_ptr(), tensor.dtype, tensor.clone()) for name, tensor in model.state_dict().items()}
    with pytest.raises(ValueError, match="requires FP32 model parameters.*low"):
        InferencePrecision("fp32").validate_model(model)
    for name, tensor in model.state_dict().items():
        pointer, dtype_before, values = before[name]
        assert tensor.data_ptr() == pointer
        assert tensor.dtype == dtype_before
        assert torch.equal(tensor, values)


def test_fp32_allows_parameterless_model_and_non_compute_buffers():
    model = torch.nn.Module()
    model.register_buffer("indices", torch.arange(4))
    model.register_buffer("frequencies", torch.ones(4, dtype=torch.float64))
    InferencePrecision("fp32").validate_model(model)
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(4)))
    InferencePrecision("fp32").validate_model(model)


@pytest.mark.parametrize("compute", ["fp32", "bf16", "fp16"])
def test_model_capability_validator_runs_once(compute):
    model = torch.nn.Linear(4, 4)
    model.validate_compute_precision = Mock()
    InferencePrecision(compute).validate_model(model)
    model.validate_compute_precision.assert_called_once_with(compute)
    model.validate_compute_precision = Mock(side_effect=ValueError("unsupported kernel"))
    with pytest.raises(ValueError, match="unsupported kernel"):
        InferencePrecision(compute).validate_model(model)
    model.validate_compute_precision.assert_called_once_with(compute)


@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16, torch.float16])
def test_real_checkpoint_preserves_storage_and_enforces_fp32(tmp_path, storage):
    from enactive.modeling.models.common.registry import load_enactive_model

    checkpoint = _tiny_checkpoint(tmp_path / "policy", storage)
    gpu = os.environ.get("ENACTIVE_RUN_PRECISION_GPU") == "1"
    if gpu:
        assert torch.cuda.is_available(), "Requested GPU precision validation requires CUDA"
    device = torch.device("cuda:0" if gpu else "cpu")
    model = load_enactive_model(checkpoint, torch_dtype="auto", device_map={"": str(device)})
    assert model.generator.gain.dtype == storage
    assert model.generator.gain.device == device
    if storage != torch.float32:
        with pytest.raises(ValueError, match="parameter generator.gain"):
            InferencePrecision("fp32").validate_model(model)
        assert model.generator.gain.dtype == storage
        return
    InferencePrecision("fp32").validate_model(model)
    predicted = model.get_action(state=[0.0] * 4, goal=[1.0] * 4)["action_pred"]
    assert predicted.dtype == torch.float32
    torch.testing.assert_close(predicted[0, :, 0].cpu(), torch.tensor([0.25, 0.5, 0.75, 1.0]))


@pytest.mark.parametrize("consumer", ["navigation", "manipulation", "single", "batch", "physical", "profiling"])
@pytest.mark.parametrize("storage", [torch.bfloat16, torch.float16])
def test_consumers_reject_real_low_precision_checkpoint_before_inference(tmp_path, monkeypatch, consumer, storage):
    from transformers import AutoProcessor
    from enactive.modeling.models.tiny.model import EnactiveTiny

    checkpoint = _tiny_checkpoint(tmp_path / "policy", storage)
    runtime_path = tmp_path / "inference.yaml"
    runtime_path.write_text("inference:\n  compute_precision: fp32\n", encoding="utf-8")
    # Each path must fail before processor loading, device moves, or model calls.
    forbidden = Mock(side_effect=AssertionError("precision rejection happened too late"))
    monkeypatch.setattr(AutoProcessor, "from_pretrained", forbidden)
    monkeypatch.setattr(EnactiveTiny, "to", forbidden)
    monkeypatch.setattr(EnactiveTiny, "get_action", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="requires FP32 model parameters.*generator.gain"):
        if consumer == "navigation":
            from enactive.runtime.inference.navigation.handler import NavigationPolicyHandler, NavigationServerConfig

            monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(checkpoint))
            monkeypatch.setenv("ENACTIVE_SIM_HIGH_POLICY", "off")
            config = replace(
                NavigationServerConfig.from_env(Path.cwd()), context_mix="none=1.0",
                debug_dir=tmp_path / "debug", runtime_path=runtime_path, compute_precision="fp32",
            )
            NavigationPolicyHandler(config)
        elif consumer == "manipulation":
            from enactive.runtime.inference.manipulation.handler import ManipulationPolicyHandler

            ManipulationPolicyHandler(
                checkpoint, runtime=InferenceRuntime(InferencePrecision("fp32")),
                device="cpu", debug_dir=tmp_path / "debug",
            )
        elif consumer == "single":
            from enactive.evaluation.open_loop.single.runtime import _single_load_model

            _single_load_model(SimpleNamespace(model_path=str(checkpoint), torch_dtype=torch.float32, device="cpu"))
        elif consumer == "batch":
            from enactive.evaluation.open_loop.batch import load_batch_worker_model

            load_batch_worker_model(
                {"model_path": str(checkpoint)}, "cpu", logging.getLogger(__name__),
                torch_dtype=torch.float32, action_dim=4,
            )
        elif consumer == "physical":
            from enactive.evaluation.open_loop.physical import _load_policy_runtime

            _load_policy_runtime(
                SimpleNamespace(inference_runtime=runtime_path),
                SimpleNamespace(model_path=str(checkpoint), device="cpu"), logger=logging.getLogger(__name__),
            )
        else:
            from tools.profiling.profile_enactive_speed import benchmark

            # The GPU-only tool must reject before allocation; no CUDA launch is needed.
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            batch_path = tmp_path / "batch.pt"
            torch.save({"state": torch.zeros(1, 4)}, batch_path)
            benchmark([
                "--checkpoint", str(checkpoint), "--batch", str(batch_path),
                "--output", str(tmp_path / "profile"), "--inference-runtime", str(runtime_path),
            ])
    forbidden.assert_not_called()


@pytest.mark.parametrize("consumer", ["single", "batch"])
def test_open_loop_loads_real_fp32_checkpoint_without_dtype_override(tmp_path, monkeypatch, consumer):
    from transformers import AutoProcessor
    from enactive.evaluation.open_loop.batch import load_batch_worker_model
    from enactive.evaluation.open_loop.single.runtime import _single_load_model

    checkpoint = _tiny_checkpoint(tmp_path / "policy", torch.float32)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: SimpleNamespace())
    settings = dict(
        model_path=str(checkpoint), metadata_path=str(checkpoint / "vla_metadata.json"),
        metadata_config_path=str(tmp_path / "data.yaml"),
        prompt_path=str(Path(__file__).resolve().parents[2] / "scripts/configs/prompts/cot_current4view_only.py"),
        context_mix_override="none=1.0", inject_rel_pose_generator_override=None,
        device="cpu", torch_dtype=torch.float32, action_dim=4, keep_gt_goal_texts=False,
        vla_primary_dataset_path=None, num_inference_steps=4, eval_output_base=str(tmp_path / "eval"),
        output_is_exact=True, normalization_path=None, normalization_task=None,
    )
    if consumer == "single":
        runtime, _ = _single_load_model(SimpleNamespace(**settings))
    else:
        runtime = load_batch_worker_model(
            settings, "cpu", logging.getLogger(__name__), torch_dtype=torch.float32, action_dim=4,
        )
    assert runtime.model.generator.gain.dtype == torch.float32
    predicted = runtime.model.get_action(state=[0.0] * 4, goal=[1.0] * 4)["action_pred"]
    assert predicted.dtype == torch.float32
    torch.testing.assert_close(predicted[0, :, 0], torch.tensor([0.25, 0.5, 0.75, 1.0]))


@pytest.mark.parametrize("compute", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16, torch.float16])
def test_inference_operator_dtype_and_parameter_storage_are_independent(compute, storage):
    gpu = os.environ.get("ENACTIVE_RUN_PRECISION_GPU") == "1"
    if gpu:
        assert torch.cuda.is_available(), "Requested GPU precision validation requires CUDA"
    device = torch.device("cuda:0" if gpu else "cpu")
    precision = InferencePrecision(compute)
    model = torch.nn.Linear(4, 4).to(device=device, dtype=storage)
    if not gpu and compute == "fp16":
        with pytest.raises(ValueError, match="not supported on CPU"):
            precision.validate_device(device)
        return
    precision.validate_device(device)
    if compute == "fp32" and storage != torch.float32:
        with pytest.raises(ValueError, match="requires FP32 model parameters"):
            precision.validate_model(model)
        return
    precision.validate_model(model)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        with precision.autocast(device):
            predicted = model(torch.ones(2, 4, device=device))
    assert predicted.dtype == precision.compute_dtype
    assert model.weight.dtype == storage
    assert torch.isfinite(predicted).all()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


def test_cpu_fp16_compute_rejected():
    with pytest.raises(ValueError, match="not supported on CPU"):
        InferencePrecision("fp16").validate_device(torch.device("cpu"))


@pytest.mark.parametrize("scope, key", [
    ("inference", "model"), ("inference", "operators"), ("inference", "checkpoint"),
    ("inference", "action_horizon"), ("inference", "robot"), ("inference", "client"),
    ("inference", "simulator"), ("inference", "parameter_precision"), ("root", "model"),
])
def test_deployment_overlay_rejects_foreign_fields_even_with_cli_overrides(tmp_path, scope, key):
    import yaml
    from enactive.runtime.inference.common.precision import load_inference_runtime

    path = tmp_path / "deployment.yaml"
    payload = {"inference": {"compute_precision": "bf16"}}
    (payload if scope == "root" else payload["inference"])[key] = "foreign-value"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match=key):
        load_inference_runtime(path, compute_precision="fp32")


@torch.no_grad()
def test_deployment_override_preserves_checkpoint_attention_and_training_precision(tmp_path):
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA
    from enactive.runtime.inference.common.precision import load_inference_runtime
    from enactive.training.sft.precision import load_training_precision_from_runtime
    from tools.ci.test_operator_registry_execution import _configured_attention_model, _observe_attention_calls
    from tools.ci.test_pi_mixed_precision_contract import joint_batch

    train_yaml = tmp_path / "train.yaml"
    train_yaml.write_text("runtime:\n  compute_precision: fp32\n")
    deploy_yaml = tmp_path / "deploy.yaml"
    deploy_yaml.write_text("inference:\n  compute_precision: fp32\n  compile_mode: default\n")
    overlay = load_inference_runtime(deploy_yaml, compute_precision="bfloat16", compile_mode="none")
    assert load_training_precision_from_runtime(train_yaml).compute_precision == "fp32"
    assert overlay.precision.compute_precision == "bf16"
    assert overlay.compile_mode == "none"

    mot, prefix = ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA
    checkpoint = tmp_path / "policy"
    _configured_attention_model(mot, prefix, "joint").save_pretrained(checkpoint)
    model = LayerwiseModel.from_pretrained(checkpoint, torch_dtype="auto")
    model.train()
    with pytest.raises(ValueError, match="while the model is training"):
        model.configure_inference_runtime(compile_mode=load_inference_runtime(deploy_yaml).compile_mode)
    model.eval()
    model.configure_inference_runtime(compile_mode=overlay.compile_mode)
    overlay.precision.validate_model(model)
    batch = {key: value for key, value in joint_batch().items() if key not in {"noise", "time", "compute_lm_loss"}}
    with overlay.precision.autocast(torch.device("cpu")), _observe_attention_calls() as calls:
        output = model.get_action(**batch, initial_noise=torch.ones(1, 3, 2), num_inference_steps=1, action_dim=2)
    assert torch.isfinite(output["action_pred"]).all()
    assert [call.executed for call in calls] == [prefix, prefix, mot, mot]


@pytest.mark.parametrize("configured, override, expected", [
    (None, [], "none"), ("reduce-overhead", [], "reduce-overhead"),
    ("reduce-overhead", ["--compile-mode", "none"], "none"),
])
def test_speed_benchmark_resolves_compile_mode(tmp_path, monkeypatch, configured, override, expected):
    from enactive.modeling.models.tiny.model import EnactiveTiny
    from tools.profiling import profile_enactive_speed as profiler

    checkpoint = _tiny_checkpoint(tmp_path / "checkpoint", torch.float32)
    runtime = tmp_path / "deploy.yaml"
    preset_args = []
    if configured is not None:
        runtime.write_text(f"inference:\n  compute_precision: bf16\n  compile_mode: {configured}\n")
        preset_args = ["--inference-runtime", str(runtime)]
    batch = tmp_path / "batch.pt"
    torch.save({"state": torch.zeros(1, 4)}, batch)
    hook = Mock()
    monkeypatch.setattr(EnactiveTiny, "configure_inference_runtime", hook)
    monkeypatch.setattr(profiler, "DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # Stop at the first GPU timing barrier, after real checkpoint loading and setup.
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=StopIteration))
    with pytest.raises(StopIteration):
        profiler.benchmark(["--checkpoint", str(checkpoint), "--batch", str(batch),
                            "--output", str(tmp_path), *preset_args, *override])
    hook.assert_called_once_with(compile_mode=expected, training=False)
