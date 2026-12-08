"""Geometry weights use an installed package without mutating Python imports."""
from __future__ import annotations

import sys
import json
import os
from contextlib import nullcontext
from types import ModuleType

import pytest
import torch

from enactive.modeling.components.geometry_memory.config import normalize_geometry_memory_config
from enactive.modeling.components.geometry_memory.vggt_omega import VGGTOmegaGeometryMemoryEncoder


@pytest.mark.parametrize("field", [
    "geometry_memory_enabled", "geometry_memory_type", "geometry_memory_model_path",
    "geometry_memory_checkpoint_filename", "geometry_memory_local_files_only",
    "geometry_memory_vlm_current_image_only", "geometry_memory_input_dim",
    "geometry_memory_image_resolution", "geometry_memory_use_text_alignment_embedding",
    "geometry_memory_code_path",
])
def test_flat_geometry_configuration_is_rejected_at_all_public_boundaries(field):
    from enactive.training.sft.args import ModelArguments
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.core.config.composition import compose_model_config
    from enactive.core.config.validation import validate_config_bundle

    with pytest.raises(TypeError, match=field):
        ModelArguments(**{field: "unused"})
    with pytest.raises(ValueError, match=field):
        ActionFlowConfig(**{field: "unused"})
    config = {"model": {"model_type": "layerwise", "generator_core": "action_flow", field: "unused"}}
    report = validate_config_bundle(model_config=config)
    assert any(field in issue.message for issue in report.errors)
    with pytest.raises(ValueError, match=field):
        compose_model_config(config, selections={"geometry_memory": "none"})


def test_grouped_geometry_config_is_the_training_and_checkpoint_contract():
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.model_wiring import build_geometry_memory_config
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

    requested = {"type": "mock", "image_resolution": 128, "projector": {"input_dim": 64}}
    resolved = build_geometry_memory_config(ModelArguments(geometry_memory=json.dumps(requested)))
    assert resolved["enabled"] is True
    assert resolved["image_resolution"] == 128
    assert resolved["projector"]["input_dim"] == 64
    config = ActionFlowConfig(geometry_memory=resolved)
    assert ActionFlowConfig.from_dict(config.to_dict()).geometry_memory == resolved
    assert build_geometry_memory_config(ModelArguments())["enabled"] is False


def test_geometry_source_path_is_rejected():
    with pytest.raises(ValueError, match="install the VGGT-Omega package"):
        normalize_geometry_memory_config({"type": "vggt_omega", "code_path": "../reference/vggt-omega"})
    assert "code_path" not in normalize_geometry_memory_config("vggt_omega")


def test_missing_geometry_dependency_fails_before_accessing_weights(monkeypatch):
    monkeypatch.setitem(sys.modules, "vggt_omega", None)
    monkeypatch.setitem(sys.modules, "vggt_omega.models", None)
    def unexpected_weight_access(self):
        pytest.fail("Missing code dependency must not download model weights")
    monkeypatch.setattr(VGGTOmegaGeometryMemoryEncoder, "_resolve_checkpoint_path", unexpected_weight_access)
    with pytest.raises(ImportError, match="installed VGGT-Omega package"):
        VGGTOmegaGeometryMemoryEncoder({"type": "vggt_omega"})


def test_installed_geometry_model_is_loaded_registered_and_frozen(monkeypatch, tmp_path):
    class InstalledModel(torch.nn.Module):
        def __init__(self, *, enable_alignment):
            super().__init__()
            assert enable_alignment is True
            self.weight = torch.nn.Parameter(torch.zeros(2))
            self.text_alignment_head = torch.nn.Module()
            self.text_alignment_head.token_norm = torch.nn.Identity()

    package, models = ModuleType("vggt_omega"), ModuleType("vggt_omega.models")
    models.VGGTOmega = InstalledModel
    package.models = models
    monkeypatch.setitem(sys.modules, "vggt_omega", package)
    monkeypatch.setitem(sys.modules, "vggt_omega.models", models)
    weights = tmp_path / "geometry.pt"
    torch.save({"weight": torch.tensor([3., 5.])}, weights)
    import_paths = list(sys.path)
    encoder = VGGTOmegaGeometryMemoryEncoder({"type": "vggt_omega", "model_path": str(weights)})
    assert sys.path == import_paths
    assert dict(encoder.named_parameters())["_model.weight"] is encoder.model.weight
    torch.testing.assert_close(encoder.state_dict()["_model.weight"], torch.tensor([3., 5.]))
    assert not encoder.model.training
    assert not encoder.model.weight.requires_grad


@pytest.fixture
def geometry_encoder_factory(monkeypatch, tmp_path):
    """Exercise the adapter with the pinned head's FP32-input LayerNorm contract."""
    class Aggregator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Conv2d(3, 8, kernel_size=1)
            self.compute_dtypes = []

        def forward(self, images):
            batch, frames, channels, height, width = images.shape
            projected = self.projection(images.reshape(-1, channels, height, width))
            self.compute_dtypes.append(projected.dtype)
            tokens = projected.mean((-2, -1)).reshape(batch, frames, 1, 8).expand(-1, -1, 4, -1)
            return [tokens], 3

    class AlignmentHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token_norm = torch.nn.LayerNorm(8)
            self.projection = torch.nn.Linear(8, 8)
            self.compute_dtypes = []

        def forward(self, aggregated_tokens_list, patch_token_start):
            # The actual pinned TextAlignmentHead performs this upcast before
            # token_norm, independently of its live parameter dtype.
            tokens = aggregated_tokens_list[-1].float()
            normalized = self.token_norm(tokens[:, :, :patch_token_start])
            projected = self.projection(normalized.mean((1, 2)))
            self.compute_dtypes.append(projected.dtype)
            return {"text_alignment_embedding": torch.nn.functional.normalize(projected, dim=-1)}

    def installed_model(*, enable_alignment):
        assert enable_alignment
        model = torch.nn.Module()
        model.aggregator = Aggregator()
        model.text_alignment_head = AlignmentHead()
        return model

    package, models = ModuleType("vggt_omega"), ModuleType("vggt_omega.models")
    models.VGGTOmega = installed_model
    package.models = models
    monkeypatch.setitem(sys.modules, "vggt_omega", package)
    monkeypatch.setitem(sys.modules, "vggt_omega.models", models)
    weights = tmp_path / "geometry.pt"
    torch.save(installed_model(enable_alignment=True).state_dict(), weights)

    def build(*, frozen, alignment):
        return VGGTOmegaGeometryMemoryEncoder({
            "type": "vggt_omega", "model_path": str(weights), "image_resolution": 16,
            "frozen": frozen, "use_text_alignment_embedding": alignment,
        })

    return build


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("storage_dtype,amp_dtype", [
    (torch.float32, None),
    (torch.bfloat16, None),
    (torch.float16, None),
    (torch.float32, torch.bfloat16),
    (torch.float32, torch.float16),
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float16),
])
@pytest.mark.parametrize("frozen", (False, True))
@pytest.mark.parametrize("alignment", (False, True))
def test_geometry_inherits_compute_without_mutating_parameters(
    geometry_encoder_factory, device, storage_dtype, amp_dtype, frozen, alignment,
):
    if device == "cuda":
        if os.environ.get("ENACTIVE_RUN_PRECISION_GPU") != "1":
            pytest.skip("Set ENACTIVE_RUN_PRECISION_GPU=1 to run CUDA geometry precision contracts")
        assert torch.cuda.is_available(), "Enabled geometry GPU contracts require CUDA"
    torch.manual_seed(23)
    encoder = geometry_encoder_factory(frozen=frozen, alignment=alignment).to(device=device, dtype=storage_dtype)
    before = {name: (id(parameter), parameter.data_ptr(), parameter.detach().clone())
              for name, parameter in encoder.named_parameters()}
    images = torch.rand(2, 2, 3, 16, 16, device=device)
    with torch.autocast(device, dtype=amp_dtype) if amp_dtype is not None else nullcontext():
        output = encoder(images)
    expected_dtype = amp_dtype or storage_dtype
    assert encoder.model.aggregator.compute_dtypes == [expected_dtype]
    if alignment:
        assert encoder.model.text_alignment_head.compute_dtypes == [expected_dtype]
    assert output.tokens.dtype == expected_dtype
    assert output.tokens.shape == (2, 5 if alignment else 4, 8)
    assert torch.isfinite(output.tokens).all()

    # Frozen geometry still feeds trainable parameters outside its no-grad scope.
    projector = torch.nn.Linear(8, 3, device=device)
    projector(output.tokens.float()).square().mean().backward()
    assert projector.weight.grad is not None and torch.isfinite(projector.weight.grad).all()
    for name, parameter in encoder.named_parameters():
        identity, pointer, value = before[name]
        assert id(parameter) == identity and parameter.data_ptr() == pointer
        assert parameter.dtype == storage_dtype
        torch.testing.assert_close(parameter.detach(), value, rtol=0, atol=0)
        if frozen:
            assert parameter.grad is None
        else:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    with torch.no_grad():
        assert not encoder(images).tokens.requires_grad
