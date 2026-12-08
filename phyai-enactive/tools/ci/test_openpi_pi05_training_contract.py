from __future__ import annotations

import inspect
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from transformers import BatchFeature

from cli.core.presets import PresetResolver
from cli.commands import openpi
from cli.commands.ckpt import _checkpoint_summary
from enactive.modeling.components.vlm.layer_call import install_decoder_call_boundary

from enactive.core.config.accelerate_materialization import materialize_accelerate_config_for_model
from enactive.core.config.validation import validate_config_bundle
from enactive.data.vla import (
    normalize_dataset_config,
    resolve_valid_action_dim_from_config,
)
from enactive.modeling.models.layerwise.action_flow.runtime import adapt_openpi_pi05_batch, adapt_pi_training_batch
from enactive.modeling.models.layerwise.action_flow.runtime import Pi05TrainingFeatureAdapter, build_pi05_policy_inputs
from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.common.training_rng import make_training_rng_key
from enactive.data.trajectory.joint_position import LeRobotV3JointPositionDataset
from enactive.modeling.components.vlm.gemma3 import load_local_gemma3_processor
from enactive.runtime.inference.manipulation.handler import ManipulationPolicyHandler
from enactive.core.prompt.config import load_prompt_adapter
from enactive.modeling.components.vlm.vision_attention import (
    INPUT_DTYPE_ATTENTION_EXECUTION_KEY,
    eager_input_dtype_attention_forward,
)
from enactive.modeling.components.vlm.paligemma import (
    PaliGemmaDecoderAdapter,
)
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import (
    LayerwiseFlowMatchingGenerator,
    create_sinusoidal_pos_embedding,
)
from enactive.modeling.models.common.diagnostics import capture_tensor_diagnostics, record_tensor_diagnostic
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    FlowmatchingGeneratorConfig,
)
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.common.mot_attention import mot_attention_bhsd
from enactive.modeling.ops.config import operator_selection_from_config, require_operator_selection
from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA
from enactive.modeling.models.common.rtc_training import sample_rtc_training_prefix_lengths
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.components import generator_core_spec
from enactive.modeling.ops.config import OperatorSelection, operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_EAGER,
    GATED_RESIDUAL_TRITON_FUSED,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_EAGER,
    GLU_PRODUCT_TRITON_FUSED,
    RMS_NORM_PROVIDER_INHERIT,
    RMS_NORM_TRITON_FUSED,
    ROTARY_PROVIDER_INHERIT,
    ROTARY_PROVIDER_TRITON_FUSED,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_PROVIDER_DEFAULT_INHERIT,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    VISION_ATTENTION_PROVIDER_SDPA,
)
from enactive.training.sft.collator_model_ready import collate_model_ready_features
from enactive.training.sft.args import EnactiveTrainingArguments, ModelArguments
from enactive.training.sft.batch_contract import derive_per_device_train_batch_size
from enactive.training.sft import model_wiring
from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from tools.ci.test_joint_position_trajectory import _config, _write_v3_fixture, _write_video
from tools.ci.test_openpi_libero_policy import _Tokenizer
from tools.ci.test_pi_gemma3_backend import _write_tiny_gemma3_processor_assets
from tools.openpi.check_openpi_pi05_lockstep import (
    _relative_series_statistics,
    _scalar_series,
)
from tools.openpi.lockstep_io import (
    FIXTURE_FIELDS,
    load_fixture_manifest,
    load_fixture_slice,
    publish_fixture,
)
from tools.openpi.run_official_jax_pi05_lockstep import _adam_moments
from tools.openpi.run_enactive_pi05_ddp_parity import _adamw_first_step_update
from tools.openpi.run_openpi_pi05_lockstep import _normalized_cuda_environment


REPO_ROOT = Path(__file__).resolve().parents[2]
OPENPI_MODEL = "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state.yaml"
GELU_TANH_MODEL = (
    "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_"
    "gelu_tanh_prefix_attention_scaled_dot_product.yaml"
)


def test_fresh_training_requires_an_existing_checkpoint(tmp_path: Path) -> None:
    from enactive.core.checkpoint.training_init import validate_training_init

    checkpoint = tmp_path / "missing-policy"
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        validate_training_init(checkpoint, {"model_type": "layerwise", "generator_core": "action_flow"})
    assert not checkpoint.exists()


def _yaml(path: str) -> dict:
    return yaml.safe_load((REPO_ROOT / path).read_text(encoding="utf-8"))


def _operators(**values: OperatorSelection | None) -> dict:
    return operators_to_dicts({name: value for name, value in values.items() if value is not None})


def test_openpi_libero_presets_encode_official_training_contract() -> None:
    data = _yaml("scripts/configs/data/openpi__libero__h10.yaml")
    model = _yaml(OPENPI_MODEL)
    runtime = _yaml("scripts/configs/runtime/vla__openpi_pi05_libero.yaml")
    normalized, data_kind = normalize_dataset_config(data)

    assert data_kind == "trajectory"
    assert data["datasets"][0]["adapter"] == "libero_joint_action"
    assert normalized["action_horizon"] == 10
    assert resolve_valid_action_dim_from_config(data) == 7
    assert "global_batch_size" not in normalized
    assert normalized["distributed_sampler_seed"] == 0
    assert normalized["datasets"][0]["require_all_episodes"] is True
    assert model["model"]["action_dim"] == 32
    assert "action_horizon" not in model["model"]
    assert model["model"]["operators"]["mot_attention"] == _operators(
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA
    )["mot_attention"]
    assert "pi05_numerical_contract" not in model["model"]

    train = runtime["training"]
    assert train["per_device_train_batch_size"] == "auto"
    assert train["gradient_accumulation_steps"] == 1
    assert train["max_steps"] == 30_000
    assert train["warmup_steps"] == 10_000
    assert train["learning_rate"] == 5e-5
    assert train["weight_decay"] == 1e-10
    assert train["adam_beta1"] == 0.9
    assert train["adam_beta2"] == 0.95
    assert train["adam_epsilon"] == 1e-8
    assert train["max_grad_norm"] == 1.0
    assert runtime["runtime"]["objectives"]["action"] == 1.0
    assert runtime["runtime"]["parameter_ema_decay"] == 0.999
    assert runtime["runtime"]["compute_precision"] == "bf16"
    assert runtime["runtime"]["parameter_precision"] == "fp32"
    assert runtime["runtime"]["optimizer_precision"] == "fp32"
    assert "parameter_storage_dtype" not in runtime["runtime"]
    assert "fsdp_reduce_dtype" not in runtime["runtime"]
    assert runtime["runtime"]["expected_global_batch_size"] == 256
    assert runtime["runtime"]["optimizer_contract"] == "adamw_all_parameters"
    assert train["lr_scheduler_type"] == "warmup_stable_decay"
    assert train["lr_scheduler_kwargs"] == {
        "num_decay_steps": 0,
        "min_lr_ratio": pytest.approx(1 / 10_001),
        "warmup_type": "linear",
    }
    assert runtime["runtime"]["enable_ddp_gradient_as_bucket_view"] is True
    assert "bf16" not in train
    assert "fp16" not in train

    report = validate_config_bundle(model_config=model, data_config=data, runtime_config=runtime, repo=REPO_ROOT)
    assert not report.errors, report.errors


def test_pi05_native_training_and_openpi_presets_share_structure() -> None:
    reference = _yaml(OPENPI_MODEL)["model"]
    production = _yaml(GELU_TANH_MODEL)["model"]
    assert reference.pop("operators") == _operators(
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA, gelu=GELU_FLAX_TANH_EAGER, glu=GLU_PRODUCT_EAGER,
    )
    assert production.pop("operators") == _operators(
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA, gelu=GELU_TANH_TORCH,
        prefix_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA,
        vision_attention=VISION_ATTENTION_PROVIDER_SDPA, glu=GLU_PRODUCT_TRITON_FUSED,
        rms_norm=RMS_NORM_TRITON_FUSED, rotary_embedding=ROTARY_PROVIDER_TRITON_FUSED,
        gated_residual=GATED_RESIDUAL_TRITON_FUSED,
    )
    assert production == reference


@pytest.mark.parametrize(
    ("runtime_path", "global_batch", "epochs", "diagnostics"),
    (
        ("scripts/configs/runtime/vla__pi05_joint_position.yaml", 48, 2, False),
        ("scripts/configs/runtime/vla__pi05_joint_position_diagnostics.yaml", 128, 3, True),
    ),
)
def test_joint_position_action_only_runtime_uses_context_mix_none(
    runtime_path: str,
    global_batch: int,
    epochs: int,
    diagnostics: bool,
) -> None:
    payload = _yaml(runtime_path)

    assert payload["runtime"]["prompt_path"] == ("scripts/configs/prompts/openpi_pi05_subtask_context_3view.py")
    assert payload["runtime"]["context_mix"] == {"none": 1.0}
    assert payload["runtime"]["optimizer_contract"] == "adamw_all_parameters"
    assert payload["runtime"]["expected_global_batch_size"] == global_batch
    assert payload["runtime"]["parameter_precision"] == "bf16"
    assert payload["runtime"]["optimizer_precision"] == "fp32"
    assert payload["runtime"]["objectives"]["language"]["weight"] == 0.0
    assert "fast_tokenizer_type" not in payload["runtime"]
    assert "fast_bpe_dir" not in payload["runtime"]
    assert bool(payload["runtime"].get("train_diagnostics_enabled", False)) is diagnostics
    assert payload["training"]["per_device_train_batch_size"] == "auto"
    assert payload["training"]["lr_scheduler_type"] == "cosine"
    assert payload["training"]["num_train_epochs"] == epochs
    assert payload["training"]["save_strategy"] == "epoch"
    assert "save_steps" not in payload["training"]
    report = validate_config_bundle(
        model_config=_yaml(GELU_TANH_MODEL),
        data_config=_yaml("scripts/configs/data/joint_position__vla_lerobot_5sets__h50.yaml"),
        runtime_config=payload,
        repo=REPO_ROOT,
    )
    assert not report.errors, report.errors


def test_joint_position_runtime_has_no_specialized_copies() -> None:
    for suffix in ("g2", "g3", "g4", "g8_fp32", "rtc"):
        assert not (REPO_ROOT / f"scripts/configs/runtime/vla__pi05_joint_position_{suffix}.yaml").exists()


def test_pi05_init_export_action_tokenizer_follows_context_mix() -> None:
    def _args() -> SimpleNamespace:
        return SimpleNamespace(
            generator_core="action_flow",
            vlm_path="hf-internal-testing/tiny-random-paligemma",
            understander_backend=None,
            state_input_mode="gen",
            adarms_layout=None,
            generator_attention_layout=None,
            operators=_operators(
                mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA,
                gelu=GELU_TANH_TORCH,
            ),
            generator_hidden_size=1024,
            generator_intermediate_size=4096,
        )

    def _runtime(context_mix: str) -> SimpleNamespace:
        return SimpleNamespace(
            context_mix=context_mix,
            fast_tokenizer_type="pi_fast",
            fast_num_bins=1000,
            fast_bpe_dir="enactive/modeling/components/fast_tokenizer/bpe_assets_pi_native",
            enable_summary=False,
        )

    data_args = SimpleNamespace(prompt_path="scripts/configs/prompts/openpi_pi05_subtask_context_3view.py")

    none_config, _ = LayerwiseModel.prepare_init_export_contract(
        _args(),
        data_args,
        runtime_args=_runtime("none=1.0"),
        action_dim=32,
        action_horizon=50,
        torch_dtype=torch.bfloat16,
    )
    cot_fut_config, _ = LayerwiseModel.prepare_init_export_contract(
        _args(),
        data_args,
        runtime_args=_runtime("cot_fut_gen=1.0"),
        action_dim=32,
        action_horizon=50,
        torch_dtype=torch.bfloat16,
    )

    assert none_config["fast_tokenizer_type"] is None
    assert cot_fut_config["fast_tokenizer_type"] == "pi_fast"


@pytest.mark.parametrize(
    ("runtime_path", "global_batch", "per_device_batch", "epochs"),
    (
        (
            "scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen.yaml",
            48,
            "auto",
            2,
        ),
        (
            "scripts/configs/runtime/vla__pi05_joint_position_cot_fut_gen_diagnostics.yaml",
            128,
            "auto",
            3,
        ),
    ),
)
def test_joint_position_cot_fut_gen_runtimes(
    runtime_path: str,
    global_batch: int,
    per_device_batch: str | int,
    epochs: int,
) -> None:
    runtime = _yaml(runtime_path)
    runtime_section = runtime["runtime"]
    assert runtime_section["prompt_path"] == ("scripts/configs/prompts/openpi_pi05_subtask_context_3view.py")
    assert runtime_section["context_mix"] == {"cot_fut_gen": 1.0}
    assert runtime_section["fast_tokenizer_type"] == "pi_fast"
    assert runtime_section["fast_bpe_dir"].endswith("bpe_assets_pi_native")
    assert runtime_section["expected_global_batch_size"] == global_batch
    assert runtime["training"]["per_device_train_batch_size"] == per_device_batch
    assert runtime["training"]["num_train_epochs"] == epochs
    report = validate_config_bundle(
        model_config=_yaml(GELU_TANH_MODEL),
        data_config=_yaml("scripts/configs/data/joint_position__vla_lerobot_5sets__h50.yaml"),
        runtime_config=runtime,
        repo=REPO_ROOT,
    )
    assert not report.errors, report.errors


@pytest.mark.parametrize(
    ("location", "field", "value"),
    (
        ("data", "pi05_numerical_contract", "jax_reference"),
        ("data", "precision", "bf16"),
        (
            "dataset",
            "operators",
            _operators(mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER),
        ),
        ("dataset", "parameter_storage_dtype", "fp32"),
        ("dataset", "fsdp_reduce_dtype", "fp32"),
        ("dataset", "global_batch_size", 256),
    ),
)
def test_data_config_rejects_model_math_and_training_runtime_fields(location, field, value) -> None:
    data = _yaml("scripts/configs/data/openpi__libero__h10.yaml")
    model = _yaml(OPENPI_MODEL)
    target = data if location == "data" else data["datasets"][0]
    target[field] = value

    report = validate_config_bundle(model_config=model, data_config=data, repo=REPO_ROOT)

    assert any(issue.code == "data.responsibility_boundary" for issue in report.errors)


def test_model_and_runtime_configs_enforce_numerical_responsibility_boundaries() -> None:
    data = _yaml("scripts/configs/data/openpi__libero__h10.yaml")
    model = _yaml(OPENPI_MODEL)
    runtime = _yaml("scripts/configs/runtime/vla__openpi_pi05_libero.yaml")
    model["model"]["precision"] = "bf16"
    runtime["runtime"]["operators"] = _operators(
        mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER
    )

    report = validate_config_bundle(
        model_config=model,
        data_config=data,
        runtime_config=runtime,
        repo=REPO_ROOT,
    )

    assert any(issue.code == "model.responsibility_boundary" for issue in report.errors)
    assert any(issue.code == "runtime.responsibility_boundary" for issue in report.errors)


def test_openpi_lockstep_fixture_is_hashed_and_rank_sliceable(tmp_path: Path) -> None:
    arrays = {
        name: np.arange(24, dtype=np.float32).reshape(4, 2, 3) + index for index, name in enumerate(FIXTURE_FIELDS)
    }
    fixture, manifest = publish_fixture(tmp_path, update_step=7, arrays=arrays)

    assert manifest["global_batch_size"] == 4
    assert load_fixture_manifest(fixture, update_step=7, verify_hashes=True) == manifest
    sliced = load_fixture_slice(fixture, start=2, stop=4)
    for name in FIXTURE_FIELDS:
        np.testing.assert_array_equal(sliced[name], arrays[name][2:4])

    with (fixture / "noise.npy").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="SHA256"):
        load_fixture_manifest(fixture, update_step=7, verify_hashes=True)


def test_openpi_lockstep_scalar_series_reports_first_divergent_step() -> None:
    official = [{"loss": value} for value in (1.0, 2.0, 3.0)]
    enactive = [{"loss": value} for value in (1.0, 2.01, 3.0)]
    report = _scalar_series(official, enactive, key="loss", rtol=0.0, atol=1e-3)
    assert report["passed"] is False
    assert report["first_failed_step"] == 2
    assert report["max_abs_step"] == 2


def test_openpi_lockstep_relative_series_reports_tail_statistics() -> None:
    official = [{"grad_norm": value} for value in (2.0, 4.0, 8.0, 16.0)]
    enactive = [{"grad_norm": value} for value in (2.0, 4.4, 7.2, 16.8)]
    report = _relative_series_statistics(official, enactive, key="grad_norm")

    assert report["max_step"] == 2
    assert report["max"] == pytest.approx(0.1)
    assert report["median"] == pytest.approx(0.075)
    assert report["final"] == pytest.approx(0.05)


def test_openpi_lockstep_finds_nested_adam_moments() -> None:
    moments = SimpleNamespace(mu="first", nu="second")
    assert _adam_moments((object(), (moments, object()))) == ("first", "second")


def test_openpi_ddp_probe_separates_adamw_update_from_fp32_parameter_delta() -> None:
    parameter = torch.tensor([1.0, 1.0e-4], dtype=torch.float32)
    gradient = torch.tensor([0.25, -0.5], dtype=torch.float32)
    update = _adamw_first_step_update(
        torch,
        parameter,
        gradient,
        learning_rate=5e-9,
        beta1=0.9,
        beta2=0.95,
        epsilon=1e-8,
        weight_decay=1e-10,
    )
    written = (parameter + update) - parameter

    assert torch.count_nonzero(update).item() == 2
    assert torch.count_nonzero(written).item() < torch.count_nonzero(update).item()


def test_openpi_lockstep_repairs_invalid_cuda_home(tmp_path: Path) -> None:
    fallback = tmp_path / "cuda"
    nvcc = fallback / "bin" / "nvcc"
    nvcc.parent.mkdir(parents=True)
    nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    nvcc.chmod(0o755)

    environment = _normalized_cuda_environment(
        {"CUDA_HOME": str(tmp_path / "missing"), "PATH": str(tmp_path / "path")},
        fallback=fallback,
    )

    assert environment["CUDA_HOME"] == str(fallback)
    assert environment["PATH"].split(":", 1)[0] == str(fallback / "bin")
    assert environment["LD_LIBRARY_PATH"].split(":", 1)[0] == str(fallback / "lib64")


def test_openpi_train_lockstep_cli_uses_disjoint_four_gpu_groups(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def capture(args, command, **kwargs):
        captured["command"] = [str(value) for value in command]
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(openpi, "run_process", capture)
    args = SimpleNamespace(
        repo=tmp_path,
        enactive_python=None,
        openpi_root="../reference/openpi",
        openpi_python=".openpi-official-venv/bin/python",
        enactive_checkpoint="output/pi05-init",
        runtime_config="scripts/configs/runtime/vla__openpi_pi05_libero.yaml",
        base_params="../reference/openpi/ckpts/openpi/pi05_base/params",
        assets_dir="../reference/openpi/ckpts/openpi/pi05_libero/assets",
        accelerate_config="scripts/configs/runtime/accelerate/fsdp_full_shard_g4_limit_all_gathers.yaml",
        workspace="outputs/analysis/lockstep",
        exchange_dir=str(tmp_path / "openpi-lockstep-test"),
        num_steps=100,
        global_batch_size=4,
        milestones=(1, 10, 100),
        official_gpus="0,1,2,3",
        enactive_gpus="4,5,6,7",
        num_workers=2,
        execution_mode="sequential",
        expected_operators=_operators(
            mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA
        ),
    )
    assert openpi.train_lockstep(args) == 0
    command = captured["command"]
    assert command[1].endswith("tools/openpi/run_openpi_pi05_lockstep.py")
    assert command[command.index("--official-gpus") + 1] == "0,1,2,3"
    assert command[command.index("--enactive-gpus") + 1] == "4,5,6,7"
    assert command[command.index("--num-steps") + 1] == "100"
    assert command[command.index("--global-batch-size") + 1] == "4"
    assert command[command.index("--runtime-config") + 1].endswith("vla__openpi_pi05_libero.yaml")
    assert command[command.index("--exchange-dir") + 1] == str(tmp_path / "openpi-lockstep-test")
    assert command[command.index("--execution-mode") + 1] == "sequential"
    assert command[command.index("--expected-operators") + 1] == json.dumps(
        _operators(mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA),
        sort_keys=True,
        separators=(",", ":"),
    )


def test_openpi_model_ready_collator_preserves_float32_actions() -> None:
    def sample(offset: float) -> dict:
        return {
            "input_ids": np.zeros(968, dtype=np.int64),
            "attention_mask": np.ones(968, dtype=np.bool_),
            "position_ids": np.arange(968, dtype=np.int64),
            "pixel_values": np.full((3, 3, 224, 224), offset, dtype=np.float32),
            "state": np.full(32, offset, dtype=np.float32),
            "actions": np.full((10, 32), offset, dtype=np.float32),
            "action_mask": np.ones((10, 32), dtype=np.bool_),
            "generator_images": np.full((8, 3, 224, 224), offset, dtype=np.float32),
            "sample_meta": {
                "training_rng_key": {
                    "version": 1,
                    "training_seed": 42,
                    "logical_epoch": 0,
                    "component_name": "test",
                    "component_index": 0,
                    "source_identity": f"sample:{offset}",
                    "sampling_cycle": 0,
                }
            },
        }

    batch = collate_model_ready_features(
        [sample(0.0), sample(1.0)],
        target_dtype=torch.bfloat16,
        preserve_float32=True,
        batch_adapter=adapt_pi_training_batch,
    )
    assert batch["input_ids"].shape == (2, 968)
    assert batch["pixel_values"].shape == (2, 3, 3, 224, 224)
    assert batch["pixel_values"].dtype == torch.float32
    assert batch["action_input"]["state"].shape == (2, 32)
    assert batch["action_input"]["action"].shape == (2, 10, 32)
    assert batch["action_input"]["action"].dtype == torch.float32
    assert batch["flow_noise_seeds"].shape == (2,)
    assert batch["flow_time_seeds"].shape == (2,)
    assert batch["flow_rtc_prefix_seeds"].shape == (2,)
    assert not torch.equal(batch["flow_noise_seeds"], batch["flow_time_seeds"])
    assert not torch.equal(batch["flow_noise_seeds"], batch["flow_rtc_prefix_seeds"])
    assert "generator_images" not in batch


@pytest.fixture
def pi05_physical_history(tmp_path):
    root = tmp_path / "physical-history"
    _write_v3_fixture(root)
    _write_video(
        root / "videos/observation.images.right/chunk-000/file-000.mp4",
        [70 + index for index in range(5)],
        shape=(12, 16),
    )
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.right"]["shape"] = [3, 12, 16]
    info_path.write_text(json.dumps(info))
    memory = {
        "type": "video_vit",
        "history": {
            "num_frames": 3,
            "interval_seconds": 0.1,
            "views": ["right_wrist", "base"],
        },
    }
    options = {"image_views": _config(root)["datasets"][0]["image_views"], "action_horizon": 2, "valid_action_dim": 14}
    dataset = LeRobotV3JointPositionDataset(root, **options, visual_memory=memory)
    baseline = LeRobotV3JointPositionDataset(root, **options)
    feature, native = dataset[2], baseline[2]
    for sample in (feature, native):
        sample["sample_meta"]["training_rng_key"] = make_training_rng_key(
            training_seed=42,
            logical_epoch=1,
            component_name="joint-history",
            component_index=0,
            source_identity="episode:0/frame:2",
            sampling_cycle=0,
        )
    tokenizer_path = tmp_path / "policy_tokenizer.model"
    tokenizer_path.write_bytes(b"encoding uses the existing fake tokenizer")
    yield SimpleNamespace(
        feature=feature,
        native=native,
        stats=dataset.norm_stats,
        memory=memory,
        tokenizer_path=tokenizer_path,
    )
    dataset.clear_runtime_caches()
    baseline.clear_runtime_caches()


@pytest.mark.parametrize("prompt_collator", [False, True])
@pytest.mark.parametrize("image_size", [16, 32])
def test_pi05_history_dataset_collator_and_online_inputs_agree(
    pi05_physical_history,
    tmp_path,
    prompt_collator,
    image_size,
) -> None:
    fixture = pi05_physical_history
    processor = None
    image_token_id = 122
    prompt_path = (
        "scripts/configs/prompts/cobot_joint_state_3view.py"
        if prompt_collator
        else "scripts/configs/prompts/openpi_pi05_instruction_3view.py"
    )
    if prompt_collator:
        processor_root = tmp_path / "processor"
        _write_tiny_gemma3_processor_assets(processor_root)
        processor = load_local_gemma3_processor(processor_root)
        processor.image_processor.size = {"height": image_size, "width": image_size}
    adapter_options = dict(
        tokenizer_path=fixture.tokenizer_path,
        norm_stats=fixture.stats,
        image_token_id=image_token_id,
        image_seq_len=4,
        image_size=image_size,
        max_token_len=20,
        prompt_collator_enabled=prompt_collator,
    )
    adapter = Pi05TrainingFeatureAdapter(**adapter_options, visual_memory=fixture.memory)
    native_adapter = Pi05TrainingFeatureAdapter(**adapter_options)
    adapter._tokenizer = native_adapter._tokenizer = _Tokenizer()
    collator_options = dict(
        processor=processor,
        target_dtype=torch.float32,
        prompt_path=prompt_path,
        include_goal_text_labels=False,
        model_ready_batch=not prompt_collator,
        consume_generator_images=False,
        preserve_model_ready_float32=True,
        training_batch_adapter=adapt_pi_training_batch,
    )
    collator = VLACoTrainDataCollator(**collator_options, training_feature_adapter=adapter)
    native_collator = VLACoTrainDataCollator(**collator_options, training_feature_adapter=native_adapter)
    torch_rng = torch.random.get_rng_state().clone()
    batch = collator([fixture.feature, fixture.feature])
    native = native_collator([fixture.native, fixture.native])
    torch.testing.assert_close(torch.random.get_rng_state(), torch_rng)
    prompt_adapter = load_prompt_adapter(prompt_path) if prompt_collator else None
    policy_config = ActionFlowConfig(understander_backend="paligemma")
    policy_config.visual_memory = fixture.memory
    policy_config.state_input_mode = "gen"
    model = SimpleNamespace(
        config=policy_config,
        understander=SimpleNamespace(
            config=SimpleNamespace(
                vision_config=SimpleNamespace(image_size=image_size),
            )
        ),
        understander_processor=processor,
        _pi05_policy_tokenizer=_Tokenizer(),
        _pi05_policy_max_token_len=20,
        _pi05_policy_image_token_id=image_token_id,
        _pi05_policy_image_seq_len=4,
        _pi05_policy_prompt_adapter=prompt_adapter,
        _pi05_policy_prompt_runtime=None,
        _pi05_policy_normalizer=PolicyNormalizer(
            {
                "state": fixture.stats["state"],
                "actions": fixture.stats["action"],
            }
        ),
    )
    online = build_pi05_policy_inputs(
        model,
        instruction=fixture.feature["instruction"],
        rgb_views=fixture.feature["rgb_views"],
        proprio_state=fixture.feature["state"],
        device=torch.device("cpu"),
        **{
            key: fixture.feature[key]
            for key in (
                "visual_memory_frames",
                "visual_memory_frame_gaps",
            )
        },
    )
    for key in (
        "visual_memory_pixel_values_videos",
        "visual_memory_video_grid_thw",
        "visual_memory_view_indices",
        "visual_memory_frame_gaps",
    ):
        torch.testing.assert_close(batch[key][:1], online[key])
        assert key not in native
    assert batch["visual_memory_pixel_values_videos"].shape == (2, 2, 3, 3, image_size, image_size)
    assert batch["visual_memory_view_indices"].tolist() == [[2, 0], [2, 0]]
    assert batch["visual_memory_video_grid_thw"].tolist() == [[[3, 2, 2], [3, 2, 2]]] * 2
    assert "visual_memory_states" not in batch
    assert "visual_memory_states" not in online
    torch.testing.assert_close(batch["action_input"]["state"][0].reshape(-1), online["action_input"]["state"][0].reshape(-1))
    np.testing.assert_array_equal(batch["visual_memory_frame_gaps"][0], [-2, -1, 0])
    for key in (
        "input_ids",
        "attention_mask",
        "pixel_values",
        "flow_noise_seeds",
        "flow_time_seeds",
        "flow_rtc_prefix_seeds",
    ):
        torch.testing.assert_close(batch[key], native[key])
    for key in ("state", "action", "action_mask"):
        torch.testing.assert_close(batch["action_input"][key], native["action_input"][key])
    assert ((batch["input_ids"] == image_token_id) & batch["attention_mask"].bool()).sum(dim=1).tolist() == [12, 12]
    assert ((online["input_ids"] == image_token_id) & online["attention_mask"].bool()).sum().item() == 12
    torch.testing.assert_close(
        batch["input_ids"][0, batch["attention_mask"][0].bool()],
        online["input_ids"][0, online["attention_mask"][0].bool()],
    )
    torch.testing.assert_close(
        batch["pixel_values"].reshape(-1, 3, image_size, image_size)[:3],
        online["pixel_values"].reshape(-1, 3, image_size, image_size),
    )


@pytest.mark.parametrize("prompt_name", ["cobot_joint_state_3view", "openpi_pi05_instruction_3view"])
def test_pi_policy_real_paligemma_processor_matches_training_serialization(prompt_name):
    from enactive.modeling.components.vlm import build_understander_backend
    from enactive.modeling.models.layerwise.action_flow.runtime import _build_pi05_processor_prompt_inputs
    from tools.ci.test_understander_model import _processor

    processor = _processor()
    processor.chat_template = (
        "{% for message in messages %}{% for item in message['content'] %}"
        "{% if item['type'] == 'image' %}<image>{% else %}{{ item['text'] }}\n{% endif %}"
        "{% endfor %}{% endfor %}"
    )
    build_understander_backend("paligemma").prepare_processor_for_prompt(processor)
    adapter = load_prompt_adapter(f"scripts/configs/prompts/{prompt_name}.py")
    images = [np.full((8, 8, 3), value, dtype=np.uint8) for value in (30, 90, 0)]
    rendered = adapter.render_sample(processor=processor, instruction="move arm", prompt_images=images)
    training, _, _, _ = adapter.tokenize_training_batch(
        processor=processor,
        text_prompts=[rendered.prompt_text],
        text_fulls=[rendered.prompt_text],
        batch_images=[images],
        batch_video_seqs=[None],
        batch_visual_memory_video_seqs=[],
        any_has_labels=False,
        enable_prompt_only_branch_training=False,
    )
    online = _build_pi05_processor_prompt_inputs(
        SimpleNamespace(understander_processor=processor, _pi05_policy_prompt_adapter=adapter),
        prompt_text=rendered.prompt_text,
        prompt_images=images,
        device=torch.device("cpu"),
        add_special_tokens=adapter.processor_add_special_tokens,
    )
    for key in ("input_ids", "attention_mask", "pixel_values"):
        torch.testing.assert_close(online[key], torch.as_tensor(np.asarray(training[key])))
    assert (online["input_ids"] == processor.image_token_id).sum().item() == 12


@pytest.mark.parametrize("right_wrist", [False, True])
@pytest.mark.parametrize("max_token_len", [8, 64])
def test_pi05_physical_train_and_infer_inputs_match(
    pi05_physical_history,
    right_wrist,
    max_token_len,
):
    fixture = pi05_physical_history
    feature = deepcopy(fixture.native)
    feature["instruction"] = "  move_red_cube\nto_plate  "
    feature["rgb_views"]["base"] = np.random.default_rng(7).integers(
        0,
        256,
        size=(173, 256, 3),
        dtype=np.uint8,
    )
    if not right_wrist:
        feature["rgb_views"].pop("right_wrist")
    encodings = []

    def encode(text, add_bos=False):
        encodings.append((text, add_bos))
        return ([2] if add_bos else []) + [ord(character) for character in text]

    tokenizer = SimpleNamespace(encode=encode)
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=fixture.tokenizer_path,
        norm_stats=fixture.stats,
        image_token_id=122,
        image_seq_len=4,
        max_token_len=max_token_len,
    )
    adapter._tokenizer = tokenizer
    training = adapter(feature)
    model = SimpleNamespace(
            config=ActionFlowConfig(understander_backend="paligemma"),
        _pi05_policy_tokenizer=tokenizer,
        _pi05_policy_max_token_len=max_token_len,
        _pi05_policy_image_token_id=122,
        _pi05_policy_image_seq_len=4,
        _pi05_policy_normalizer=PolicyNormalizer(
            {
                "state": fixture.stats["state"],
                "actions": fixture.stats["action"],
            }
        ),
        rlt_actor=object(),
    )
    online = build_pi05_policy_inputs(
        model,
        instruction=feature["instruction"],
        rgb_views=feature["rgb_views"],
        proprio_state=feature["state"],
        device=torch.device("cpu"),
    )
    assert encodings == [("move red cube to plate", True), ("\n", False)] * 2
    for key in ("input_ids", "attention_mask"):
        np.testing.assert_array_equal(training[key], online[key][0].numpy())
    np.testing.assert_array_equal(training["pixel_values"], online["pixel_values"].numpy())
    assert training["pixel_values"].shape == (3, 3, 224, 224)
    np.testing.assert_array_equal(training["state"], online["action_input"]["state"][0].numpy())
    np.testing.assert_array_equal(feature["state"], online["action_input"]["physical_state"][0].numpy())
    assert training["state"].dtype == np.float32
    assert np.all(training["state"][len(feature["state"]) :] == 0)
    assert training["attention_mask"][8:12].tolist() == [right_wrist] * 4
    expected_language_tokens = min(max_token_len, len("move red cube to plate") + 2)
    assert training["attention_mask"][12:].sum() == expected_language_tokens


@pytest.mark.parametrize(
    "malformation",
    [
        "absent",
        "missing_camera",
        "unknown_camera",
        "wrong_count",
        "unequal_count",
        "wrong_current_image",
        "retired_states",
        "future_gap",
    ],
)
def test_pi05_history_rejects_misaligned_or_incomplete_raw_samples(pi05_physical_history, malformation):
    fixture = pi05_physical_history
    sample = deepcopy(fixture.feature)
    frames = sample["visual_memory_frames"]
    if malformation == "absent":
        sample.pop("visual_memory_frames")
    elif malformation == "missing_camera":
        frames.pop("base")
    elif malformation == "unknown_camera":
        frames["front"] = frames.pop("base")
    elif malformation == "wrong_count":
        sample["visual_memory_frames"] = {view: history[1:] for view, history in frames.items()}
        sample["visual_memory_frame_gaps"] = sample["visual_memory_frame_gaps"][1:]
    elif malformation == "unequal_count":
        frames["base"] = frames["base"][1:]
    elif malformation == "wrong_current_image":
        frames["base"][-1] = np.zeros_like(frames["base"][-1])
    elif malformation == "retired_states":
        sample["visual_memory_states"] = np.zeros((3, 14), dtype=np.float32)
    elif malformation == "future_gap":
        sample["visual_memory_frame_gaps"] = np.asarray([-2, 1, 0], dtype=np.float32)
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None,
        norm_stats=fixture.stats,
        image_token_id=122,
        image_seq_len=4,
        image_size=16,
        prompt_collator_enabled=True,
        visual_memory=fixture.memory,
    )
    with pytest.raises(ValueError):
        adapter(sample)


def test_pi05_history_reordered_mapping_preserves_camera_identity(pi05_physical_history):
    fixture = pi05_physical_history
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None,
        norm_stats=fixture.stats,
        image_token_id=122,
        image_seq_len=4,
        image_size=16,
        prompt_collator_enabled=True,
        visual_memory=fixture.memory,
    )
    original = adapter(fixture.feature)
    reordered = adapter(
        {
            **fixture.feature,
            "visual_memory_frames": dict(reversed(list(fixture.feature["visual_memory_frames"].items()))),
        }
    )
    assert reordered["visual_memory_view_indices"].tolist() == [[2, 0]]
    torch.testing.assert_close(
        original["visual_memory_pixel_values_videos"],
        reordered["visual_memory_pixel_values_videos"],
    )


def test_manipulation_history_tracks_time_and_does_not_commit_failed_requests():
    handler = object.__new__(ManipulationPolicyHandler)
    handler._visual_memory_history_config = {
        "num_frames": 3,
        "interval_seconds": 1.0,
        "views": "all",
    }
    handler.model_runtime_metadata = {"policy_image_views": ["base", "left_wrist", "right_wrist"]}
    handler._visual_history = []
    handler._visual_history_clock = None
    for timestamp, value in [(0.0, 0), (0.2, 1), (0.9, 2), (1.4, 3), (2.2, 4)]:
        observation = SimpleNamespace(
            raw={"timestamp_s": timestamp},
            rgb_views={view: np.full((8, 8, 3), value, dtype=np.uint8) for view in ("base", "left_wrist")},
            proprio_state=np.full(14, value, dtype=np.float32),
        )
        before = list(handler._visual_history)
        inputs, pending, clock = handler._visual_memory_inputs(observation)
        assert handler._visual_history == before
        retry_inputs, retry_pending, _ = handler._visual_memory_inputs(observation)
        assert len(retry_pending) == len(pending)
        np.testing.assert_array_equal(retry_inputs["visual_memory_frames"]["base"], inputs["visual_memory_frames"]["base"])
        handler._visual_history, handler._visual_history_clock = pending, clock
    assert list(inputs["visual_memory_frames"]) == ["base", "left_wrist"]
    np.testing.assert_array_equal([frame[0, 0, 0] for frame in inputs["visual_memory_frames"]["base"]], [1, 2, 4])
    np.testing.assert_allclose(inputs["visual_memory_frame_gaps"], [-2.0, -1.3, 0])
    assert [record[0] for record in pending] == [0.2, 0.9, 1.4, 2.2]
    # A distinct observation may share a timestamp. Request-ID replay is handled
    # by infer(), before this selector is called.
    next_observation = SimpleNamespace(**{**vars(observation), "rgb_views": {view: np.full((8, 8, 3), 5, dtype=np.uint8) for view in observation.rgb_views}})
    next_inputs, next_pending, _ = handler._visual_memory_inputs(next_observation)
    assert len(next_pending) == len(pending) + 1
    np.testing.assert_array_equal([frame[0, 0, 0] for frame in next_inputs["visual_memory_frames"]["base"]], [1, 2, 5])
    assert handler._visual_history is pending
    with pytest.raises(ValueError, match="monotone clock"):
        handler._visual_memory_inputs(SimpleNamespace(**{**vars(observation), "raw": {"timestamp_s": 2.1}}))
    for sensors in ({"a": 1.0, "b": float("nan")}, {"b": float("nan"), "a": 1.0}):
        with pytest.raises(ValueError, match="sensor timestamps"):
            handler._visual_memory_inputs(
                SimpleNamespace(**{**vars(observation), "raw": {"sensor_timestamps": sensors}})
            )


def test_direct_action_entry_rejects_generation_that_would_drop_history():
    from enactive.modeling.models.layerwise.action_flow.runtime import build_mot_understander_condition

    model = SimpleNamespace(
        config=SimpleNamespace(
            visual_memory={
                "type": "video_vit",
                "history": {"num_frames": 3},
            }
        )
    )
    with pytest.raises(ValueError, match="generated-label inference would omit history"):
        build_mot_understander_condition(model, {"input_ids": torch.tensor([[1, 2]]), "infer_generate": True})


@pytest.mark.parametrize("parameter_dtype", (torch.float32, torch.bfloat16))
def test_pi_projection_boundary_follows_parameter_precision(parameter_dtype) -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace()
    module.action_in_proj = torch.nn.Linear(4, 8)
    module.action_time_mlp_in = torch.nn.Linear(8, 8)
    module.action_time_mlp_out = torch.nn.Linear(8, 8)
    module.action_out_proj = torch.nn.Linear(8, 4)
    module.to(dtype=parameter_dtype)

    # 0.501 and 0.502 both quantize to 0.5 in bfloat16; keep them in float32 into sinusoidal encoding.
    distinct_times = torch.tensor([0.501, 0.502], dtype=torch.float32)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        action_features, adarms_cond = module._build_action_gen(
            torch.randn(2, 3, 4),
            distinct_times,
        )
        action_output = module._project_action_output(torch.randn(2, 3, 8, dtype=torch.bfloat16))
        (action_features.sum() + adarms_cond.sum() + action_output.sum()).backward()

    assert action_features.dtype == parameter_dtype
    assert adarms_cond.dtype == torch.float32
    assert not torch.allclose(adarms_cond[0], adarms_cond[1])
    assert action_output.dtype == torch.float32
    assert all(parameter.grad is not None for parameter in module.parameters())


def test_openpi_pi05_adarms_projection_enters_bf16_action_expert() -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace(adarms_layout="split_per_norm")
    module.generator_model = torch.nn.Identity()
    module.adarms_final_proj = torch.nn.Linear(8, 24).to(dtype=torch.bfloat16)

    condition = torch.randn(2, 8, dtype=torch.float32, requires_grad=True)
    hidden = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
    projected = module._project_adarms(module.adarms_final_proj, condition)
    output = module._split_gen_final_norm(hidden, condition)
    output.float().sum().backward()

    assert projected.dtype is torch.float32
    assert output.dtype is torch.bfloat16
    assert module.adarms_final_proj.weight.grad is not None
    assert condition.grad is not None
    assert hidden.grad is not None


def test_openpi_pi05_time_embedding_matches_jax_float32_contract() -> None:
    time = torch.tensor([0.1234567, 0.875], dtype=torch.float32)
    actual = create_sinusoidal_pos_embedding(
        time,
        dimension=8,
        min_period=4e-3,
        max_period=4.0,
        calculation_dtype=torch.float32,
    )
    fraction = torch.linspace(0.0, 1.0, 4, dtype=torch.float32)
    period = 4e-3 * (4.0 / 4e-3) ** fraction
    sinusoid_input = time[:, None] * (1.0 / period * 2 * torch.pi)[None, :]
    expected = torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=1)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert actual.dtype == torch.float32


def test_rtc_time_embedding_preserves_the_scalar_token_contract() -> None:
    scalar_time = torch.tensor([0.25, 0.75], dtype=torch.float32)
    token_time = scalar_time[:, None].expand(-1, 3)

    scalar = create_sinusoidal_pos_embedding(
        scalar_time,
        dimension=8,
        min_period=4e-3,
        max_period=4.0,
        calculation_dtype=torch.float32,
    )
    token = create_sinusoidal_pos_embedding(
        token_time,
        dimension=8,
        min_period=4e-3,
        max_period=4.0,
        calculation_dtype=torch.float32,
    )

    torch.testing.assert_close(token, scalar[:, None, :].expand(-1, 3, -1), rtol=0.0, atol=0.0)


def test_rtc_prefix_sampling_keeps_one_valid_postfix_step() -> None:
    action_mask = torch.zeros((3, 5, 2))
    action_mask[0, :5] = 1
    action_mask[1, :2] = 1

    lengths = sample_rtc_training_prefix_lengths(
        action_mask,
        max_delay_steps=3,
        prefix_lengths=torch.full((3,), 3),
    )

    assert lengths.tolist() == [3, 1, 0]


def test_rtc_prefix_sampling_requires_explicit_sample_identity() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        sample_rtc_training_prefix_lengths(
            torch.ones((2, 5, 2), dtype=torch.bool),
            max_delay_steps=3,
        )


def test_rtc_prefix_sampling_is_stable_under_batch_reordering() -> None:
    action_mask = torch.ones((3, 5, 2))
    seeds = torch.tensor([101, 202, 303])
    reference = sample_rtc_training_prefix_lengths(
        action_mask,
        max_delay_steps=3,
        seeds=seeds,
    )
    order = torch.tensor([2, 0, 1])
    reordered = sample_rtc_training_prefix_lengths(
        action_mask[order],
        max_delay_steps=3,
        seeds=seeds[order],
    )

    torch.testing.assert_close(reordered[torch.argsort(order)], reference)


def test_rtc_inference_hard_clamps_the_committed_prefix() -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace(
        action_horizon=4,
        action_dim=2,
        rtc_training_max_delay_steps=2,
        pi0_use_cfg=False,
        state_input_mode="und",
    )
    module.num_inference_timesteps = 1
    module._ensure_bound = lambda: None
    module._encode_prefix = lambda *_args, **_kwargs: ([], None, False)
    seen_times = []

    def build_action_gen(actions, token_time):
        seen_times.append(token_time.clone())
        return actions, torch.zeros((*token_time.shape, 2))

    module._build_action_gen = build_action_gen
    module._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features,
        torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    module._read_suffix = lambda **kwargs: torch.zeros_like(kwargs["gen_tokens"])
    module._project_action_output = lambda output: output
    prefix = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])

    output = module._run_inference_denoising(
        und_context=BatchFeature({}),
        state=torch.zeros((1, 1, 2)),
        initial_noise=torch.full((1, 4, 2), 9.0),
        action_prefix=prefix,
        action_prefix_length=2,
    )

    torch.testing.assert_close(output["action_pred"][:, :2], prefix)
    assert seen_times[0].tolist() == [[0.0, 0.0, 1.0, 1.0]]


def test_valid_only_inference_masks_padding_before_every_velocity_prediction() -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace(
        action_horizon=2,
        action_dim=3,
        flow_matching_padding_mode=FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
        rtc_training_max_delay_steps=0,
        pi0_use_cfg=False,
        state_input_mode="und",
    )
    module.num_inference_timesteps = 2
    module._ensure_bound = lambda: None
    module._encode_prefix = lambda *_args, **_kwargs: ([], None, False)
    seen_actions = []

    def build_action_gen(actions, token_time):
        seen_actions.append(actions.clone())
        return actions, token_time

    module._build_action_gen = build_action_gen
    module._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features,
        torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    module._read_suffix = lambda **kwargs: torch.ones_like(kwargs["gen_tokens"])
    module._project_action_output = lambda output: output
    action_mask = torch.tensor([[[True, True, False]]])

    output = module._run_inference_denoising(
        und_context=BatchFeature({}),
        state=torch.zeros((1, 1, 3)),
        initial_noise=torch.tensor([[[1.0, 2.0, 9.0], [3.0, 4.0, 8.0]]]),
        action_mask=action_mask,
    )

    assert len(seen_actions) == 2
    assert all(torch.count_nonzero(value[..., 2]).item() == 0 for value in seen_actions)
    # Match the official eager solver: the final update is returned without an
    # additional mask, while callers consume only valid action dimensions.
    torch.testing.assert_close(output["action_pred"][..., 2], torch.full((1, 2), -0.5))


def test_valid_only_inference_requires_an_explicit_action_mask() -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace(
        action_horizon=2,
        action_dim=3,
        flow_matching_padding_mode=FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
        rtc_training_max_delay_steps=0,
        pi0_use_cfg=False,
        state_input_mode="und",
    )
    module.num_inference_timesteps = 1
    module._ensure_bound = lambda: None

    with pytest.raises(ValueError, match="requires action_input.action_mask"):
        module._run_inference_denoising(
            und_context=BatchFeature({}),
            state=torch.zeros((1, 1, 3)),
            initial_noise=torch.zeros((1, 2, 3)),
        )


def test_valid_only_training_free_rtc_guidance_excludes_padding_dimensions() -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace(
        action_horizon=2,
        action_dim=3,
        flow_matching_padding_mode=FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
        rtc_training_max_delay_steps=0,
        pi0_use_cfg=False,
        state_input_mode="und",
    )
    module.num_inference_timesteps = 1
    module._ensure_bound = lambda: None
    module._encode_prefix = lambda *_args, **_kwargs: ([], None, False)
    module._build_action_gen = lambda actions, token_time: (actions, token_time)
    module._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features,
        torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    module._read_suffix = lambda **kwargs: torch.ones_like(kwargs["gen_tokens"])
    module._project_action_output = lambda output: output

    with torch.no_grad():
        output = module._run_inference_denoising(
            und_context=BatchFeature({}),
            state=torch.zeros((1, 1, 3)),
            initial_noise=torch.zeros((1, 2, 3)),
            action_mask=torch.tensor([[[True, True, False]]]),
            action_prefix=torch.tensor([[[0.25, -0.5, 0.0]]]),
            action_prefix_length=1,
            action_prefix_strategy="training-free",
        )

    torch.testing.assert_close(
        output["action_pred"][..., 2],
        torch.full((1, 2), -1.0),
    )


def test_training_free_rtc_guidance_does_not_require_trained_prefix_checkpoint() -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace(
        action_horizon=4,
        action_dim=2,
        rtc_training_max_delay_steps=0,
        pi0_use_cfg=False,
        state_input_mode="und",
    )
    module.num_inference_timesteps = 1
    module._ensure_bound = lambda: None
    module._encode_prefix = lambda *_args, **_kwargs: ([], None, False)
    seen_times = []

    def build_action_gen(actions, token_time):
        seen_times.append(token_time.clone())
        return actions, torch.zeros((*token_time.shape, 2))

    module._build_action_gen = build_action_gen
    module._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features,
        torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    module._read_suffix = lambda **kwargs: torch.zeros_like(kwargs["gen_tokens"])
    module._project_action_output = lambda output: output
    prefix = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])

    with torch.no_grad():
        output = module._run_inference_denoising(
            und_context=BatchFeature({}),
            state=torch.zeros((1, 1, 2)),
            initial_noise=torch.zeros((1, 4, 2)),
            action_prefix=prefix,
            action_prefix_length=2,
            action_prefix_strategy="training-free",
        )

    expected = torch.zeros((1, 4, 2))
    expected[:, :2] = 5.0 * prefix
    torch.testing.assert_close(output["action_pred"], expected)
    assert output["rtc_strategy"] == "training_free"
    assert seen_times[0].tolist() == [1.0]


def test_training_rtc_checkpoint_drives_trained_prefix_inference() -> None:
    restored = ActionFlowConfig.from_dict(
        {
            "model_type": "layerwise",
            "generator_core": "action_flow",
            "operators": generator_core_spec("action_flow").operators.default_selections(),
            "action_horizon": 4,
            "dit_config": {
                "generator_cfg": {
                    "action_horizon": 4,
                    "action_dim": 2,
                    "state_input_mode": "und",
                    "rtc_training_max_delay_steps": 2,
                }
            },
        }
    )
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = FlowmatchingGeneratorConfig.from_dict(restored.dit_config["generator_cfg"])
    module.num_inference_timesteps = 2
    module._ensure_bound = lambda: None
    module._encode_prefix = lambda *_args, **_kwargs: ([], None, False)
    module._build_action_gen = lambda actions, token_time: (actions, token_time)
    module._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features,
        torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    module._read_suffix = lambda **kwargs: 0.2 * kwargs["gen_tokens"] + 0.05 * kwargs["adarms_cond"][:, :, None]
    module._project_action_output = lambda output: output
    previous = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
    prefix = previous[:, 2:4]
    initial_noise = torch.tensor([[[0.9, -0.7], [0.5, -0.3], [0.1, 0.2], [-0.4, 0.8]]])

    output = module._run_inference_denoising(
        und_context=BatchFeature({}),
        state=torch.zeros((1, 1, 2)),
        initial_noise=initial_noise,
        action_prefix=prefix,
        action_prefix_length=2,
        action_prefix_strategy="trained-prefix",
    )

    assert module.config.rtc_training_max_delay_steps == 2
    torch.testing.assert_close(
        output["action_pred"],
        torch.tensor(
            [
                [
                    [5.0, 6.0],
                    [7.0, 8.0],
                    [0.04599999636411667, 0.12700000405311584],
                    [-0.35899999737739563, 0.6129999756813049],
                ]
            ]
        ),
        rtol=0.0,
        atol=0.0,
    )


def test_rtc_config_rejects_delay_at_or_beyond_horizon() -> None:
    with pytest.raises(ValueError, match="smaller|action_horizon"):
        FlowmatchingGeneratorConfig(action_horizon=10, rtc_training_max_delay_steps=10)


def test_rtc_config_serializes_checkpoint_capability() -> None:
    config = FlowmatchingGeneratorConfig(
        action_horizon=50,
        rtc_training_max_delay_steps=10,
    )

    assert config.to_dict()["rtc_training_max_delay_steps"] == 10


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("pi0_use_training_rtc", True),
        ("rtc_train_max_delay", 5),
        ("rtc_train_delay_sampling", "uniform"),
        ("rtc_training_delay_sampling", "uniform"),
    ),
)
def test_pi_config_rejects_retired_training_rtc_fields(field: str, value) -> None:
    with pytest.raises(ValueError, match="Retired Pi training RTC fields"):
        ActionFlowConfig.from_dict(
            {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "operators": generator_core_spec("action_flow").operators.default_selections(),
                "dit_config": {"generator_cfg": {field: value}},
            }
        )


def test_flow_config_rejects_retired_rtc_sampling_axis() -> None:
    with pytest.raises(ValueError, match="Retired training RTC fields"):
        FlowmatchingGeneratorConfig(rtc_training_delay_sampling="uniform")


@pytest.mark.parametrize("compute_dtype", (torch.bfloat16, torch.float16))
def test_pi_llm_inputs_follow_active_compute_precision(compute_dtype) -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.config = SimpleNamespace()
    context = {
        "inputs_embeds": torch.randn(2, 5, 8),
        "deepstack_visual_embeds": [torch.randn(2, 5, 8)],
    }
    with torch.autocast(device_type="cpu", dtype=compute_dtype):
        prepared, gen_tokens = module._prepare_pi_inputs(
            context,
            torch.randn(2, 3, 8),
        )

    assert prepared["inputs_embeds"].dtype == compute_dtype
    assert prepared["deepstack_visual_embeds"][0].dtype == compute_dtype
    assert gen_tokens.dtype == compute_dtype


def test_inference_runtime_can_disable_an_existing_compiled_suffix() -> None:
    flow = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(flow)
    flow.generator_memory = None
    flow._compiled_read_suffix = lambda **kwargs: None
    model = SimpleNamespace(training=False, generator=SimpleNamespace(flow_model=flow))

    ActionFlowCore.configure_inference_runtime(model, compile_mode="none")

    assert flow._compiled_read_suffix is None


@pytest.mark.parametrize("use_cfg", [False, True])
def test_compiled_suffix_receives_normalized_cfg_context_and_tokens(use_cfg: bool) -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.eval()
    module.config = SimpleNamespace(
        action_horizon=2,
        action_dim=2,
        rtc_training_max_delay_steps=0,
        pi0_use_cfg=use_cfg,
        cfg_scale=2.0,
        state_input_mode="und",
    )
    module.num_inference_timesteps = 2
    module._ensure_bound = lambda: None
    module._encode_prefix = lambda *_args, **_kwargs: ([], None, False)
    module._build_action_gen = lambda actions, time: (actions, time)
    module._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features,
        torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    module._project_action_output = lambda output: output
    seen = []

    def compiled_suffix(**kwargs):
        context = kwargs["und_context"]
        assert type(context) is dict
        assert kwargs["_inputs_normalized"] is True
        assert kwargs["gen_tokens"].dtype == context["inputs_embeds"].dtype == torch.bfloat16
        assert context["inputs_embeds"].shape[0] == (2 if use_cfg else 1)
        if use_cfg:
            assert torch.count_nonzero(context["inputs_embeds"][1:]) == 0
        seen.append(context)
        return torch.ones_like(kwargs["gen_tokens"])

    module._compiled_read_suffix = compiled_suffix
    context = BatchFeature(
        {
            "inputs_embeds": torch.ones(1, 3, 2),
            "position_ids": torch.arange(3).unsqueeze(0),
            "und_pad_mask": torch.ones(1, 3, dtype=torch.bool),
        }
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = module._run_inference_denoising(
            und_context=context,
            state=torch.zeros(1, 1, 2),
            initial_noise=torch.ones(1, 2, 2),
        )
    assert len(seen) == 2
    torch.testing.assert_close(output["action_pred"], torch.zeros(1, 2, 2))


def test_pi_attention_is_checkpoint_local_and_backend_owns_vlm_formulas() -> None:
    calls = []

    class Backend:
        def configure_pi_model_numerics(
            self,
            vlm_model,
            *,
            generator_model,
            operators,
            vision_qkv_layout,
        ) -> None:
            assert operators["gelu"] == GELU_FLAX_TANH_EAGER.to_dict()
            assert operators["glu"] == GLU_PRODUCT_EAGER.to_dict()
            assert operators["rms_norm"] == RMS_NORM_PROVIDER_INHERIT.to_dict()
            assert vision_qkv_layout == "separate"
            assert operators["vision_attention_scaling"] == (
                VISION_SCALING_TENSOR_DIVIDE_EAGER.to_dict()
            )
            assert operators["text_embedding_scaling"] == (
                TEXT_SCALING_TENSOR_MULTIPLY_EAGER.to_dict()
            )
            assert operators["rotary_embedding"] == ROTARY_PROVIDER_INHERIT.to_dict()
            calls.append((vlm_model, generator_model))

    class FlowModel:
        generator_model = None
        config = SimpleNamespace()

    model = object.__new__(LayerwiseModel)
    torch.nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.generator = SimpleNamespace(
        flow_model=FlowModel(),
    )
    model.understander = torch.nn.Identity()
    model.understander_backend = Backend()
    model.config = ActionFlowConfig(
        operators=_operators(mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER)
    )

    model._configure_pi_model_numerics()

    assert calls == [(model.understander, None)]
    assert model.generator.flow_model.config.operators["prefix_attention"] == (
        ATTENTION_PROVIDER_DEFAULT_INHERIT.to_dict()
    )
    assert model.generator.flow_model.config.operators["gated_residual"] == (
        GATED_RESIDUAL_EAGER.to_dict()
    )
    assert model.config.operator("mot_attention") == ATTENTION_QK_SOFTMAX_FP32_EAGER
    assert model.config.dit_config["generator_cfg"]["operators"]["mot_attention"] == (
        ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()
    )


def test_pi_config_serializes_attention_once_at_model_level() -> None:
    config = ActionFlowConfig(
        operators=_operators(mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER),
        dit_config={"generator_cfg": {"action_dim": 32}},
    )

    serialized = config.to_dict()
    assert serialized["operators"]["mot_attention"] == _operators(
        mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER
    )["mot_attention"]
    assert "mot_attention_implementation" not in serialized["dit_config"]["generator_cfg"]
    assert "pi05_numerical_contract" not in serialized


@pytest.mark.parametrize(
    "attention",
    (
        ATTENTION_QK_SOFTMAX_FP32_EAGER,
        ATTENTION_SCALED_DOT_PRODUCT_SDPA,
        ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ),
)
@pytest.mark.parametrize("activation", (GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH))
def test_pi_attention_and_mlp_activation_contracts_are_independent(
    attention: OperatorSelection,
    activation: OperatorSelection,
) -> None:
    config = ActionFlowConfig(
        operators=_operators(mot_attention=attention, gelu=activation),
    )

    serialized = config.to_dict()
    assert serialized["operators"]["mot_attention"] == _operators(mot_attention=attention)["mot_attention"]
    assert serialized["operators"]["gelu"] == _operators(gelu=activation)["gelu"]
    assert config.dit_config["generator_cfg"]["operators"]["mot_attention"] == attention.to_dict()
    assert "gelu_implementation" not in config.dit_config["generator_cfg"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("mot_attn_implementation", ATTENTION_QK_SOFTMAX_FP32_EAGER.key),
        ("pi05_numerical_contract", "jax_reference"),
        ("openpi_pi05_dtype_contract", True),
        ("openpi_pi05_compute_dtype", "float16"),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("deserialize", [False, True])
def test_runtime_rejects_retired_attention_and_numerical_fields(field, value, nested, deserialize):
    raw = {"model_type": "layerwise", "generator_core": "action_flow", "operators": generator_core_spec("action_flow").operators.default_selections()}
    if nested:
        raw["dit_config"] = {"generator_cfg": {field: value}}
    else:
        raw[field] = value
    with pytest.raises(ValueError, match=field):
        ActionFlowConfig.from_dict(raw) if deserialize else ActionFlowConfig(**raw)
    assert (raw["dit_config"]["generator_cfg"] if nested else raw)[field] == value


def test_checkpoint_inspection_reports_only_resolved_operator(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-7"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "operators": generator_core_spec("action_flow").operators.default_selections(),
                "dit_config": {"generator_cfg": {}},
            }
        ),
        encoding="utf-8",
    )

    summary = _checkpoint_summary(checkpoint)

    assert summary["operators"]["mot_attention"] == _operators(
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA
    )["mot_attention"]
    assert summary["operators"]["gelu"] == _operators(gelu=GELU_FLAX_TANH_EAGER)["gelu"]
    assert summary["flow_matching_padding_mode"] == "padded_denoise"
    assert summary["rtc_training_max_delay_steps"] == 0
    assert summary["rtc_strategies"] == ["training_free"]
    assert "pi05_numerical_contract" not in summary
    assert "pi05_parity_level" not in summary


def test_checkpoint_inspection_reports_pi_rtc_strategy_capabilities(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-rtc"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "operators": generator_core_spec("action_flow").operators.default_selections(),
                "dit_config": {
                    "generator_cfg": {
                        "rtc_training_max_delay_steps": 3,
                        "flow_matching_padding_mode": "valid_only",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    summary = _checkpoint_summary(checkpoint)

    assert summary["rtc_training_max_delay_steps"] == 3
    assert summary["rtc_strategies"] == ["trained_prefix", "training_free"]
    assert summary["flow_matching_padding_mode"] == "valid_only"


def test_new_pi_config_rejects_auto_operator() -> None:
    with pytest.raises(ValueError, match="Unsupported operators.mot_attention pair"):
        ActionFlowConfig(operators={"mot_attention": OperatorSelection("auto", "auto")})


def test_checkpoint_operator_is_preserved_without_explicit_human_override(monkeypatch, tmp_path: Path) -> None:
    checkpoint_config = ActionFlowConfig(
        operators=_operators(mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA),
    )
    captured = {}
    checkpoint_config.save_pretrained(tmp_path / "checkpoint")

    def capture_load(path, **kwargs):
        captured["path"] = path
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(model_wiring, "load_enactive_model", capture_load)
    model_wiring.load_enactive_checkpoint_model(
        tmp_path / "checkpoint",
        model_type="layerwise",
        torch_dtype=torch.float32,
        model_args=SimpleNamespace(operators=None),
    )

    assert captured["config"].operator("mot_attention") == ATTENTION_SCALED_DOT_PRODUCT_SDPA
    assert captured["config"].dit_config["generator_cfg"]["operators"]["mot_attention"] == (
        ATTENTION_SCALED_DOT_PRODUCT_SDPA.to_dict()
    )


def test_pi_h10_init_is_retargeted_to_data_h50_before_construction(
    monkeypatch,
    tmp_path: Path,
) -> None:
    checkpoint_config = ActionFlowConfig(
        action_horizon=10,
        dit_config={"generator_cfg": {"action_horizon": 10}},
    )
    captured = {}
    checkpoint_config.save_pretrained(tmp_path / "checkpoint")
    monkeypatch.setattr(
        model_wiring,
        "load_enactive_model",
        lambda _path, **kwargs: captured.update(kwargs) or object(),
    )

    model_wiring.load_enactive_checkpoint_model(
        tmp_path / "checkpoint",
        model_type="layerwise",
        torch_dtype=torch.bfloat16,
        model_args=SimpleNamespace(
            generator_attention_layout=None,
            operators=None,
        ),
        action_horizon=50,
    )

    config = captured["config"]
    assert config.action_horizon == 50
    assert config.dit_config["generator_cfg"]["action_horizon"] == 50
    assert config.to_dict()["action_horizon"] == 50
    assert config.to_dict()["dit_config"]["generator_cfg"]["action_horizon"] == 50


def test_fixed_horizon_model_rejects_data_mismatch() -> None:
    with pytest.raises(ValueError, match="does not support shape-safe Horizon retargeting"):
        EnactiveBase.apply_training_action_horizon_contract(
            SimpleNamespace(action_horizon=8),
            action_horizon=10,
        )


def test_training_parameter_precision_overrides_checkpoint_construction_dtype(monkeypatch, tmp_path: Path) -> None:
    checkpoint_config = ActionFlowConfig(dtype="float32")
    captured = {}
    checkpoint_config.save_pretrained(tmp_path / "checkpoint")
    monkeypatch.setattr(
        model_wiring,
        "load_enactive_model",
        lambda _path, **kwargs: captured.update(kwargs) or object(),
    )

    model_wiring.load_enactive_checkpoint_model(
        tmp_path / "checkpoint",
        model_type="layerwise",
        torch_dtype=torch.bfloat16,
        model_args=SimpleNamespace(operators=None),
    )

    assert captured["torch_dtype"] is torch.bfloat16
    assert captured["config"].dtype is torch.bfloat16


def test_explicit_operator_override_is_applied_before_construction(monkeypatch, tmp_path: Path) -> None:
    checkpoint_config = ActionFlowConfig(
        operators=_operators(mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA)
    )
    captured = {}
    checkpoint_config.save_pretrained(tmp_path / "checkpoint")
    monkeypatch.setattr(
        model_wiring,
        "load_enactive_model",
        lambda _path, **kwargs: captured.update(kwargs) or object(),
    )

    model_wiring.load_enactive_checkpoint_model(
        tmp_path / "checkpoint",
        model_type="layerwise",
        torch_dtype=torch.float32,
        model_args=ModelArguments(
            generator_core="action_flow",
            operators=_operators(mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER),
        ),
    )

    assert captured["config"].operator("mot_attention") == ATTENTION_QK_SOFTMAX_FP32_EAGER
    assert captured["config"].dit_config["generator_cfg"]["operators"]["mot_attention"] == (
        ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()
    )


def test_grouped_parity_tool_rejects_sdpa_config() -> None:
    config = ActionFlowConfig(
        operators=_operators(mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA)
    )

    with pytest.raises(ValueError, match="requires operators.mot_attention="):
        require_operator_selection(config, "mot_attention", expected=ATTENTION_QK_SOFTMAX_FP32_EAGER, default=ATTENTION_SCALED_DOT_PRODUCT_SDPA)


@pytest.mark.parametrize(
    ("override", "expected"),
    (
        (None, ATTENTION_SCALED_DOT_PRODUCT_SDPA),
        (ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_QK_SOFTMAX_FP32_EAGER),
    ),
)
def test_video_action_flow_attention_math_is_resolved_before_layer_construction(
    monkeypatch,
    tmp_path: Path,
    override,
    expected,
) -> None:
    checkpoint_config = VideoActionFlowConfig(
        operators=_operators(mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA)
    )
    captured = {}
    checkpoint_config.save_pretrained(tmp_path / "checkpoint")
    monkeypatch.setattr(
        model_wiring,
        "load_enactive_model",
        lambda _path, **kwargs: captured.update(kwargs) or object(),
    )

    model_wiring.load_enactive_checkpoint_model(
        tmp_path / "checkpoint",
        model_type="layerwise",
        torch_dtype=torch.float32,
        model_args=ModelArguments(
            generator_core="video_action_flow",
            operators=_operators(mot_attention=override),
        ),
    )

    assert captured["config"].operator("mot_attention") == expected


def test_archived_fused_pi_preset_declares_its_legacy_attention_math() -> None:
    model = _yaml(
        "scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state_fused_per_layer_adarms.yaml"
    )["model"]
    assert model["adarms_layout"] == "fused_per_layer"
    assert model["operators"]["mot_attention"] == _operators(
        mot_attention=ATTENTION_SCALED_DOT_PRODUCT_SDPA
    )["mot_attention"]


@pytest.mark.parametrize("adarms_layout", ["fused_per_layer", "split_per_norm"])
def test_checkpoint_default_attention_is_independent_of_adarms_layout(adarms_layout) -> None:
    raw = {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "operators": generator_core_spec("action_flow").operators.default_selections(),
        "dit_config": {"generator_cfg": {"adarms_layout": adarms_layout}},
    }
    restored = ActionFlowConfig.from_dict(raw)
    direct = ActionFlowConfig(**raw)
    assert (
        restored.operator("mot_attention")
        == direct.operator("mot_attention")
        == ATTENTION_SCALED_DOT_PRODUCT_SDPA
    )
    assert restored.dit_config["generator_cfg"]["operators"]["mot_attention"] == (
        ATTENTION_SCALED_DOT_PRODUCT_SDPA.to_dict()
    )
    assert "mot_attention_implementation" not in raw["dit_config"]["generator_cfg"]


def test_new_generator_config_does_not_derive_attention_from_adarms_layout() -> None:
    config = FlowmatchingGeneratorConfig(adarms_layout="fused_per_layer")
    assert operator_selection_from_config(config, "mot_attention", default=ATTENTION_SCALED_DOT_PRODUCT_SDPA) == ATTENTION_SCALED_DOT_PRODUCT_SDPA


def test_openpi_siglip_attention_keeps_scaling_and_softmax_in_bf16() -> None:
    query = torch.randn(2, 4, 5, 8, dtype=torch.bfloat16)
    key = torch.randn(2, 4, 5, 8, dtype=torch.bfloat16)
    value = torch.randn(2, 4, 5, 8, dtype=torch.bfloat16)

    output, weights = eager_input_dtype_attention_forward(
        None,
        query,
        key,
        value,
        None,
    )
    denominator = torch.sqrt(torch.tensor(8, dtype=torch.bfloat16))
    expected_weights = torch.softmax(
        torch.matmul(query / denominator, key.transpose(-1, -2)),
        dim=-1,
        dtype=torch.bfloat16,
    )
    expected_output = torch.matmul(expected_weights, value).transpose(1, 2).contiguous()

    assert weights.dtype == torch.bfloat16
    assert torch.equal(weights, expected_weights)
    assert torch.equal(output, expected_output)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_openpi_siglip_attention_preserves_bool_and_additive_causal_masks(dtype) -> None:
    query = torch.randn(2, 4, 3, 8, dtype=dtype)
    key, value = torch.randn_like(query), torch.randn_like(query)
    keep = torch.ones(3, 3, dtype=torch.bool).tril()
    additive = torch.zeros(3, 3, dtype=dtype).masked_fill(~keep, torch.finfo(dtype).min)
    bool_output, bool_weights = eager_input_dtype_attention_forward(None, query, key, value, keep)
    additive_output, additive_weights = eager_input_dtype_attention_forward(
        None,
        query,
        key,
        value,
        additive,
    )
    torch.testing.assert_close(bool_output, additive_output, rtol=0, atol=0)
    torch.testing.assert_close(bool_weights, additive_weights, rtol=0, atol=0)
    assert additive_weights[..., ~keep].count_nonzero() == 0
    assert additive_weights[..., 0, 0].eq(1).all()


@pytest.mark.parametrize(
    "implementation",
    ["eager", "sdpa", INPUT_DTYPE_ATTENTION_EXECUTION_KEY],
)
def test_explicit_vision_backend_is_not_overridden(implementation) -> None:
    from enactive.modeling.components.vlm.vision_attention import configure_vision_attention

    vision_model = SimpleNamespace(config=SimpleNamespace(_attn_implementation=implementation))
    configure_vision_attention(vision_model)
    assert vision_model.config._attn_implementation == implementation


def test_pi_grouped_attention_uses_fp32_qk_accumulation() -> None:
    query = torch.randn(2, 4, 5, 8, dtype=torch.bfloat16)
    key = torch.randn(2, 1, 5, 8, dtype=torch.bfloat16)
    value = torch.randn(2, 1, 5, 8, dtype=torch.bfloat16)
    mask = torch.ones(2, 5, 5, dtype=torch.bool)
    output = mot_attention_bhsd(
        query,
        key,
        value,
        mask,
        num_key_value_groups=4,
        mot_attention=ATTENTION_QK_SOFTMAX_FP32_EAGER,
    )

    scaled_query = query * (query.shape[-1] ** -0.5)
    grouped_query = scaled_query.reshape(2, 1, 4, 5, 8).permute(0, 3, 1, 2, 4)
    sequenced_key = key.permute(0, 2, 1, 3)
    logits = torch.einsum("btkgh,bskh->bkgts", grouped_query.float(), sequenced_key.float())
    probabilities = torch.softmax(logits, dim=-1).to(dtype=torch.bfloat16)
    sequenced_value = value.permute(0, 2, 1, 3)
    expected = torch.einsum("bkgts,bskh->btkgh", probabilities, sequenced_value).reshape(2, 5, 4, 8)
    assert output.dtype == torch.bfloat16
    assert torch.equal(output, expected)


def test_openpi_trainer_uses_one_all_parameter_adamw_group_and_training_owned_scheduler(tmp_path: Path) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    args = EnactiveTrainingArguments(
        output_dir=str(tmp_path),
        learning_rate=5e-5,
        weight_decay=1e-10,
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,
        warmup_steps=10_000,
        lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs={
            "num_decay_steps": 0,
            "min_lr_ratio": 1 / 10_001,
            "warmup_type": "linear",
        },
        report_to=[],
    )
    trainer = VLACoTrainer(
        model=model,
        args=args,
        trainer_runtime_config=TrainerRuntimeConfig(optimizer_contract="adamw_all_parameters"),
    )
    optimizer = trainer.create_optimizer()
    assert len(optimizer.param_groups) == 1
    assert len(optimizer.param_groups[0]["params"]) == len(list(model.parameters()))
    assert optimizer.param_groups[0]["weight_decay"] == 1e-10
    assert optimizer.param_groups[0]["betas"] == (0.9, 0.95)
    scheduler = trainer.create_scheduler(30_000, optimizer)
    assert scheduler.get_last_lr()[0] == pytest.approx(5e-5 / 10_001)
    optimizer.step()
    scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(5e-5 * (1 / 10_001 + (1 - 1 / 10_001) / 10_000))


def test_lr_scheduler_type_controls_curve_with_all_parameter_optimizer(tmp_path: Path) -> None:
    def curve(scheduler_type: str) -> list[float]:
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([parameter], lr=5e-5)
        args = EnactiveTrainingArguments(
            output_dir=str(tmp_path / scheduler_type),
            learning_rate=5e-5,
            warmup_steps=2,
            lr_scheduler_type=scheduler_type,
            report_to=[],
        )
        trainer = object.__new__(VLACoTrainer)
        trainer.args = args
        trainer.optimizer = optimizer
        trainer.lr_scheduler = None
        scheduler = trainer.create_scheduler(10, optimizer)
        values = [scheduler.get_last_lr()[0]]
        for _ in range(10):
            optimizer.step()
            scheduler.step()
            values.append(scheduler.get_last_lr()[0])
        return values

    constant = curve("constant_with_warmup")
    cosine = curve("cosine")
    assert constant[2] == pytest.approx(5e-5)
    assert constant[-1] == pytest.approx(5e-5)
    assert cosine[2] == pytest.approx(5e-5)
    assert cosine[-1] == pytest.approx(0.0)


def test_openpi_data_contract_is_owned_by_pi_runtime() -> None:
    parameters = inspect.signature(ActionFlowCore.forward).parameters
    for name in (
        "position_ids",
        "noise",
        "time",
        "flow_noise_seeds",
        "flow_time_seeds",
        "flow_rtc_prefix_seeds",
    ):
        assert name in parameters
    assert "rtc_prefix_seeds" in inspect.signature(LayerwiseFlowMatchingGenerator.forward).parameters
    assert "openpi_input_contract" not in parameters
    assert "openpi_train_augmentation" not in parameters

    pixel_values = torch.zeros(2, 3, 3, 8, 8)
    model = SimpleNamespace(
        understander_backend=SimpleNamespace(uses_pi_reference_numerics=True),
    )
    adapted = adapt_openpi_pi05_batch(
        model,
        {"pixel_values": pixel_values},
        training=True,
        image_training_augmentation="none",
    )
    assert adapted["pixel_values"].shape == (6, 3, 8, 8)

    flattened = torch.zeros(6, 3, 8, 8)
    adapted_flattened = adapt_openpi_pi05_batch(
        model,
        {"pixel_values": flattened},
        training=True,
    )
    assert adapted_flattened["pixel_values"].shape == (6, 3, 8, 8)


def test_model_diagnostics_are_context_scoped_and_not_openpi_model_state() -> None:
    value = torch.tensor([1.0])
    with capture_tensor_diagnostics() as diagnostics:
        record_tensor_diagnostic("sample", value)
        record_tensor_diagnostic("sample", torch.tensor([2.0]))
    record_tensor_diagnostic("outside", torch.tensor([3.0]))

    assert torch.equal(diagnostics.values["sample"], value)
    assert "outside" not in diagnostics.values
    assert "_openpi_parity" not in inspect.getsource(LayerwiseFlowMatchingGenerator)


def test_pi_prefix_suffix_layer_body_keeps_gradient_checkpointing() -> None:
    module = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(module)
    module.generator_memory = None
    module.gradient_checkpointing = True
    module.gradient_checkpointing_kwargs = {"use_reentrant": False}
    calls: list[int] = []

    def body(hidden_states):
        calls.append(1)
        return hidden_states.square()

    hidden_states = torch.ones(1, 2, 3, requires_grad=True)
    output = module._maybe_checkpoint(body, hidden_states)
    output.sum().backward()

    assert len(calls) == 2
    assert hidden_states.grad is not None


def test_paligemma_layers_route_manual_mot_through_fsdp_call_hooks() -> None:
    class _ToyDecoderLayer(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states + 1

    layer = _ToyDecoderLayer()
    install_decoder_call_boundary([layer])

    assert PaliGemmaDecoderAdapter.supports_fsdp_layer_forward is True
    assert type(layer).__name__ == "_ToyDecoderLayer"
    torch.testing.assert_close(layer(torch.tensor(2.0)), torch.tensor(3.0))
    torch.testing.assert_close(
        layer(torch.tensor(2.0), _enactive_fn=lambda current_layer: current_layer(torch.tensor(4.0))),
        torch.tensor(5.0),
    )


def test_openpi_accelerate_layout_uses_official_process_count() -> None:
    ref = PresetResolver(REPO_ROOT).resolve("accelerate", "ddp-g8")
    assert ref.path == (REPO_ROOT / "scripts/configs/runtime/accelerate/ddp_g8.yaml").resolve()
    payload = _yaml("scripts/configs/runtime/accelerate/ddp_g8.yaml")
    assert payload["num_processes"] == 8
    assert payload["distributed_type"] == "MULTI_GPU"
    runtime = TrainerRuntimeConfig(
        enable_ddp_static_graph=True,
        enable_ddp_gradient_as_bucket_view=True,
        optimizer_contract="adamw_all_parameters",
        parameter_ema_decay=0.999,
    )
    assert runtime.enable_ddp_static_graph is True
    assert runtime.enable_ddp_gradient_as_bucket_view is True
    assert runtime.parameter_ema_decay == 0.999


def test_openpi_four_gpu_presets_preserve_global_batch_and_one_precision_setting() -> None:
    resolver = PresetResolver(REPO_ROOT)
    accelerate = resolver.resolve("accelerate", "fsdp-limit-all-gathers-g4")
    legacy_accelerate = resolver.resolve("accelerate", "fsdp-openpi-pi05-g4")
    runtime_ref = resolver.resolve("runtime", "openpi-pi05-libero")
    model = _yaml(OPENPI_MODEL)
    runtime = _yaml(str(runtime_ref.path.relative_to(REPO_ROOT)))

    assert (
        accelerate.path
        == (REPO_ROOT / "scripts/configs/runtime/accelerate/fsdp_full_shard_g4_limit_all_gathers.yaml").resolve()
    )
    assert legacy_accelerate.path == accelerate.path
    source_accelerate_payload = _yaml(str(accelerate.path.relative_to(REPO_ROOT)))
    assert "fsdp_auto_wrap_policy" not in source_accelerate_payload["fsdp_config"]
    assert "fsdp_transformer_layer_cls_to_wrap" not in source_accelerate_payload["fsdp_config"]
    materialized_accelerate_payload = materialize_accelerate_config_for_model(source_accelerate_payload, model)
    assert materialized_accelerate_payload["distributed_type"] == "FSDP"
    assert materialized_accelerate_payload["num_processes"] == 4
    assert materialized_accelerate_payload["mixed_precision"] == "no"
    assert materialized_accelerate_payload["fsdp_config"]["fsdp_sharding_strategy"] == "FULL_SHARD"
    assert materialized_accelerate_payload["fsdp_config"]["fsdp_use_orig_params"] is True
    assert materialized_accelerate_payload["fsdp_config"]["fsdp_state_dict_type"] == "SHARDED_STATE_DICT"
    assert set(materialized_accelerate_payload["fsdp_config"]["fsdp_transformer_layer_cls_to_wrap"].split(",")) == {
        "GemmaDecoderLayer",
        "SiglipEncoderLayer",
    }
    assert "model_name_or_path" not in model["model"]
    assert runtime["training"]["per_device_train_batch_size"] == "auto"
    assert runtime["training"]["gradient_accumulation_steps"] == 1
    assert (
        derive_per_device_train_batch_size(
            expected_global_batch_size=runtime["runtime"]["expected_global_batch_size"],
            world_size=4,
            gradient_accumulation_steps=runtime["training"]["gradient_accumulation_steps"],
        )
        == 64
    )
    assert "parameter_storage_dtype" not in runtime["runtime"]
    assert "fsdp_reduce_dtype" not in runtime["runtime"]
    assert runtime["runtime"]["compute_precision"] == "bf16"
    assert runtime["runtime"]["parameter_precision"] == "fp32"
    assert runtime["training"]["save_total_limit"] == 2


def test_openpi_eight_gpu_fsdp_preserves_global_batch_and_one_precision_setting() -> None:
    resolver = PresetResolver(REPO_ROOT)
    accelerate = resolver.resolve("accelerate", "fsdp-limit-all-gathers-g8")
    legacy_accelerate = resolver.resolve("accelerate", "fsdp-openpi-pi05-g8")
    runtime_ref = resolver.resolve("runtime", "openpi-pi05-libero")
    model = _yaml(OPENPI_MODEL)
    runtime = _yaml(str(runtime_ref.path.relative_to(REPO_ROOT)))

    assert (
        accelerate.path
        == (REPO_ROOT / "scripts/configs/runtime/accelerate/fsdp_full_shard_g8_limit_all_gathers.yaml").resolve()
    )
    assert legacy_accelerate.path == accelerate.path
    source_accelerate_payload = _yaml(str(accelerate.path.relative_to(REPO_ROOT)))
    assert "fsdp_auto_wrap_policy" not in source_accelerate_payload["fsdp_config"]
    assert "fsdp_transformer_layer_cls_to_wrap" not in source_accelerate_payload["fsdp_config"]
    materialized_accelerate_payload = materialize_accelerate_config_for_model(source_accelerate_payload, model)
    assert materialized_accelerate_payload["distributed_type"] == "FSDP"
    assert materialized_accelerate_payload["num_processes"] == 8
    assert materialized_accelerate_payload["mixed_precision"] == "no"
    assert materialized_accelerate_payload["fsdp_config"]["fsdp_sharding_strategy"] == "FULL_SHARD"
    assert materialized_accelerate_payload["fsdp_config"]["fsdp_use_orig_params"] is True
    assert set(materialized_accelerate_payload["fsdp_config"]["fsdp_transformer_layer_cls_to_wrap"].split(",")) == {
        "GemmaDecoderLayer",
        "SiglipEncoderLayer",
    }
    assert runtime["training"]["per_device_train_batch_size"] == "auto"
    assert runtime["training"]["gradient_accumulation_steps"] == 1
    assert (
        derive_per_device_train_batch_size(
            expected_global_batch_size=runtime["runtime"]["expected_global_batch_size"],
            world_size=8,
            gradient_accumulation_steps=runtime["training"]["gradient_accumulation_steps"],
        )
        == 32
    )
    assert "parameter_storage_dtype" not in runtime["runtime"]
    assert "fsdp_reduce_dtype" not in runtime["runtime"]
    assert runtime["runtime"]["compute_precision"] == "bf16"
    assert runtime["runtime"]["parameter_precision"] == "fp32"
    assert runtime["runtime"]["parameter_ema_decay"] == 0.999
    assert runtime["training"]["save_total_limit"] == 2


def test_openpi_sixteen_gpu_hsdp_uses_paligemma_wrap_classes() -> None:
    resolver = PresetResolver(REPO_ROOT)
    accelerate = resolver.resolve("accelerate", "fsdp-limit-all-gathers-g16")
    legacy_accelerate = resolver.resolve("accelerate", "fsdp-openpi-pi05-g16")
    model = _yaml(OPENPI_MODEL)
    source_payload = _yaml(str(accelerate.path.relative_to(REPO_ROOT)))

    assert (
        accelerate.path
        == (REPO_ROOT / "scripts/configs/runtime/accelerate/fsdp_hsdp_g16_limit_all_gathers_multinode.yaml").resolve()
    )
    assert legacy_accelerate.path == accelerate.path
    assert "fsdp_auto_wrap_policy" not in source_payload["fsdp_config"]
    assert "fsdp_transformer_layer_cls_to_wrap" not in source_payload["fsdp_config"]
    payload = materialize_accelerate_config_for_model(source_payload, model)
    assert payload["distributed_type"] == "FSDP"
    assert payload["num_machines"] == 2
    assert payload["num_processes"] == 16
    assert payload["fsdp_config"]["fsdp_sharding_strategy"] == "HYBRID_SHARD_ZERO2"
    assert payload["fsdp_config"]["fsdp_use_orig_params"] is True
    assert set(payload["fsdp_config"]["fsdp_transformer_layer_cls_to_wrap"].split(",")) == {
        "GemmaDecoderLayer",
        "SiglipEncoderLayer",
    }
