"""Batched feature storage and actual operator execution under ambient AMP."""

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
from enactive.training.rl.policies.rlt_batched import BatchedRLTFeatures, _load_selective_feature_model
from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER


@pytest.fixture
def process_compute():
    precision = torch.get_float32_matmul_precision()
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.mha.set_fastpath_enabled(fastpath)


class ComputingFeature(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Linear(9, 8)
        self.backbone = torch.nn.Linear(8, 8).bfloat16()
        self.rlt_module, self.rlt_actor = object(), None

    def configure_policy_input_runtime(self, **kwargs):
        self.runtime = kwargs

    def extract_rl_observation_batch(self, *, instructions, rgb_views, proprio_state):
        first = self.stem(proprio_state.to(self.stem.weight.dtype))
        second = self.backbone(first.to(self.backbone.weight.dtype))
        self.observed = (torch.is_autocast_enabled("cpu"), first.dtype, second.dtype)
        return {"z_rl": second, "proprio": proprio_state, "ref_chunk": first[:, None].expand(-1, 10, -1)}


@pytest.fixture
def fixture(monkeypatch):
    from enactive.core.checkpoint import policy_loader
    from enactive.modeling.models.common import registry

    model = ComputingFeature()
    runtime = {"parameter_precision": "fp32", "parameter_precision_overrides": {"backbone": "bf16"}}
    monkeypatch.setattr(policy_loader, "validate_loadable_policy_checkpoint", lambda _: {"runtime": runtime})

    def load(path, *, torch_dtype, config=None):
        if torch_dtype != "auto":
            model.to(torch_dtype)
        if config is not None:
            model.config = config
        return model

    monkeypatch.setattr(registry, "load_enactive_model", load)
    cfg = OmegaConf.create(
        {
            "model_path": "fixture",
            "compute_precision": "checkpoint",
            "parameter_precision": "auto",
            "compute_contract": "checkpoint_selective_no_autocast",
            "num_steps": 5,
            "z_dim": 8,
            "proprio_dim": 9,
            "num_action_chunks": 10,
            "action_dim": 8,
        }
    )
    obs = {
        "states": torch.arange(18).reshape(2, 9).float() * 0.03,
        "task_descriptions": ["insert"] * 2,
        "main_images": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
        "wrist_images": torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
    }
    return cfg, model, obs


def test_selective_storage_and_operator_results_ignore_outer_amp(fixture):
    cfg, model, obs = fixture
    original = {name: value.clone() for name, value in model.state_dict().items()}
    feature = BatchedRLTFeatures(cfg)
    plain = feature.extract_rlt_obs(obs)
    assert model.observed == (False, torch.float32, torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ambient = feature.extract_rlt_obs(obs)
        assert torch.is_autocast_enabled("cpu")
    assert model.observed == (False, torch.float32, torch.bfloat16)
    for key in plain:
        assert plain[key].dtype == torch.float32 and torch.equal(plain[key], ambient[key])
    for name, value in model.state_dict().items():
        assert value.dtype == original[name].dtype and torch.equal(value, original[name])
    assert not any(p.requires_grad for p in model.parameters())


def test_native_registry_dispatch_keeps_selective_storage(fixture):
    from rlinf.models import get_model
    from enactive.training.rl.policies.rlt_batched import register_batched_rlt_models

    cfg, model, obs = fixture
    cfg.model_type, cfg.precision, cfg.is_lora, cfg.load_to_device = "enactive_rlt_features", "bf16", False, False
    register_batched_rlt_models()
    feature = get_model(cfg)
    feature.extract_rlt_obs(obs)
    assert model.observed == (False, torch.float32, torch.bfloat16)


def test_explicit_compute_applies_in_real_feature_builder_without_rng_or_storage_changes(fixture, process_compute):
    cfg, model, obs = fixture
    cfg.float32_matmul_precision, cfg.mha_fastpath_enabled = "high", True
    torch.set_float32_matmul_precision("highest")
    torch.backends.mha.set_fastpath_enabled(False)
    rng = torch.get_rng_state().clone()
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    cuda_initialized = torch.cuda.is_initialized()
    feature = BatchedRLTFeatures(cfg)
    assert torch.get_float32_matmul_precision() == "high"
    assert torch.backends.cuda.matmul.allow_tf32
    assert torch.backends.mha.get_fastpath_enabled()
    assert torch.equal(torch.get_rng_state(), rng)
    feature.extract_rlt_obs(obs)
    assert torch.get_float32_matmul_precision() == "high"
    assert torch.backends.mha.get_fastpath_enabled()
    assert torch.cuda.is_initialized() == cuda_initialized
    for name, value in model.state_dict().items():
        assert value.dtype == initial[name].dtype and torch.equal(value, initial[name])


def test_omitted_compute_preserves_ambient_settings(fixture, process_compute):
    cfg, _, _ = fixture
    torch.set_float32_matmul_precision("highest")
    torch.backends.mha.set_fastpath_enabled(False)
    BatchedRLTFeatures(cfg)
    assert torch.get_float32_matmul_precision() == "highest"
    assert not torch.backends.mha.get_fastpath_enabled()


def test_registered_feature_model_passes_validated_config_without_changing_precision(fixture):
    from tools.ci.test_pi05_alignment_preset import _source_config
    from rlinf.models import get_model
    from enactive.training.rl.policies.rlt_batched import register_batched_rlt_models

    cfg, model, _ = fixture
    selected = _source_config()
    selected.apply_operators_override({"mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER})
    cfg.model_config = selected.to_dict()
    cfg.model_type, cfg.precision, cfg.is_lora, cfg.load_to_device = "enactive_rlt_features", "bf16", False, False
    register_batched_rlt_models()
    get_model(cfg)
    assert model.config.operator("mot_attention") == ATTENTION_QK_SOFTMAX_FP32_EAGER
    assert model.stem.weight.dtype == torch.float32
    assert model.backbone.weight.dtype == torch.bfloat16


def test_fresh_feature_initialization_rounds_values_without_changing_loading_storage(fixture):
    cfg, model, _ = fixture
    cfg.initialization = {"version": 1, "parameter_value_precision_overrides": {"stem": "bf16"}}
    original = {name: parameter.clone() for name, parameter in model.named_parameters()}
    identities = {name: (id(parameter), parameter.untyped_storage().data_ptr()) for name, parameter in model.named_parameters()}
    feature = BatchedRLTFeatures(cfg)
    assert feature.initialization_receipt["application_count"] == 1
    for name, parameter in model.named_parameters():
        expected = original[name].bfloat16().to(original[name].dtype) if name.startswith("stem.") else original[name]
        assert torch.equal(parameter, expected)
        assert (id(parameter), parameter.untyped_storage().data_ptr()) == identities[name]
        assert parameter.dtype == original[name].dtype


@pytest.mark.parametrize(
    "field,value",
    [("float32_matmul_precision", "invalid"), ("mha_fastpath_enabled", "true"), ("mha_fastpath_enabled", 1)],
)
def test_invalid_compute_rejected_before_process_changes(fixture, process_compute, field, value):
    cfg, _, _ = fixture
    cfg[field] = value
    before = (torch.get_float32_matmul_precision(), torch.backends.mha.get_fastpath_enabled())
    with pytest.raises(ValueError, match=field):
        BatchedRLTFeatures(cfg)
    assert (torch.get_float32_matmul_precision(), torch.backends.mha.get_fastpath_enabled()) == before


def test_compute_override_requires_selective_contract(fixture):
    cfg, _, _ = fixture
    del cfg.compute_contract
    cfg.float32_matmul_precision = "high"
    with pytest.raises(ValueError, match="checkpoint_selective_no_autocast"):
        BatchedRLTFeatures(cfg)


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_legacy_loading_and_actual_compute_remain_unchanged(fixture, dtype):
    cfg, model, obs = fixture
    del cfg.compute_contract
    cfg.compute_precision = cfg.parameter_precision = dtype
    feature = BatchedRLTFeatures(cfg)
    feature.extract_rlt_obs(obs)
    expected = torch.float32 if dtype == "fp32" else torch.bfloat16
    assert all(p.dtype == expected for p in model.parameters())
    assert model.observed == (dtype == "bf16", expected, expected)


@pytest.mark.parametrize(
    "field,value", [("compute_precision", "bf16"), ("parameter_precision", "fp32"), ("compute_contract", "unknown")]
)
def test_explicit_compute_conflicts_are_rejected(fixture, field, value):
    cfg, _, _ = fixture
    cfg[field] = value
    with pytest.raises(ValueError, match="precision|compute_contract"):
        BatchedRLTFeatures(cfg)


def test_real_layerwise_checkpoint_auto_loader_preserves_all_storage(tmp_path, monkeypatch):
    from enactive.core.checkpoint import policy_loader
    from enactive.core.checkpoint.metadata import build_parameter_storage_metadata
    from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model

    model = tiny_joint_model(mixed=True, layers=1)
    runtime = build_parameter_storage_metadata(
        model.named_parameters(remove_duplicate=False), named_buffers=model.named_buffers()
    )
    model.save_pretrained(tmp_path)
    # This test isolates real config/safetensors restore; normalizer/tokenizer
    # sidecar validation is independently covered by checkpoint integration.
    monkeypatch.setattr(policy_loader, "validate_loadable_policy_checkpoint", lambda _: {"runtime": runtime})
    loaded = _load_selective_feature_model(tmp_path, {"runtime": runtime})
    expected = model.state_dict()
    assert {p.dtype for p in loaded.parameters()} == {torch.float32, torch.bfloat16}
    for name, value in loaded.state_dict().items():
        assert value.dtype == expected[name].dtype and torch.equal(value, expected[name]), name
