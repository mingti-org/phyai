"""Explicit activation choices survive config loading without global mutation."""

import json
import math
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F
from transformers import GemmaConfig, GemmaModel, SiglipVisionConfig, SiglipVisionModel
import yaml

from cli.app import build_parser
from cli.commands.ckpt import _checkpoint_summary
from cli.commands.config import _summarize_yaml
from enactive.modeling.components.vlm.paligemma import (
    _configure_pi_gemma_gelu,
    _configure_pi_siglip_gelu,
    _pi_gelu_class,
)
from enactive.core.config.naming import model_config_filename_errors
from enactive.core.config.validation import validate_config_bundle
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.arithmetic_spec import GLU_PRODUCT_EAGER
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
)
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA, VISION_ATTENTION_INPUT_DTYPE_EAGER


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("selection", [GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH, GELU_ERF_TORCH])
def test_activation_values_and_gradients_follow_explicit_operator(selection, dtype):
    x = torch.tensor([-3.0, -1.25, -0.125, 0, 0.125, 1.25, 3.0], dtype=dtype, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    actual = _pi_gelu_class(selection)()(x)
    if selection == GELU_FLAX_TANH_EAGER:
        # The existing unfused expression rounds at the activation dtype.
        scale = torch.tensor(math.sqrt(2 / math.pi), dtype=dtype)
        expected = reference_x * (0.5 * (1 + torch.tanh(scale * (reference_x + 0.044715 * reference_x.pow(3)))))
    else:
        expected = F.gelu(reference_x, approximate="none" if selection == GELU_ERF_TORCH else "tanh")
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference_x.grad, rtol=0, atol=0)
    assert actual.dtype == dtype


def test_erf_value_and_derivative_match_analytic_formula():
    x = torch.linspace(-4, 4, 33, dtype=torch.float64, requires_grad=True)
    actual = _pi_gelu_class(GELU_ERF_TORCH)()(x)
    expected = 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))
    expected_grad = 0.5 * (1 + torch.erf(x / math.sqrt(2))) + x * torch.exp(-x.square() / 2) / math.sqrt(2 * math.pi)
    (grad,) = torch.autograd.grad(actual.sum(), x)
    torch.testing.assert_close(actual, expected, atol=1e-15, rtol=1e-14)
    torch.testing.assert_close(grad, expected_grad, atol=1e-15, rtol=1e-14)
    assert not torch.equal(actual, F.gelu(x, approximate="tanh"))


@pytest.mark.parametrize("kind", ["vision", "language"])
def test_instances_and_layers_keep_independent_activation_modules(kind):
    def make_model():
        if kind == "vision":
            return SiglipVisionModel(
                SiglipVisionConfig(
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    image_size=16,
                    patch_size=8,
                )
            ).vision_model
        return GemmaModel(
            GemmaConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
            )
        )

    def activations(model):
        if kind == "vision":
            return [layer.mlp.activation_fn for layer in model.encoder.layers]
        return [layer.mlp.act_fn for layer in model.layers]

    configure = _configure_pi_siglip_gelu if kind == "vision" else _configure_pi_gemma_gelu
    a, b = make_model(), make_model()
    configure(a, selection=GELU_ERF_TORCH)
    configure(b, selection=GELU_TANH_TORCH)
    a_modules, b_modules = activations(a), activations(b)
    assert len({id(module) for module in a_modules + b_modules}) == 4
    x = torch.tensor([-1.25, 0.125, 1.25])
    for module in a_modules:
        torch.testing.assert_close(module(x), F.gelu(x, approximate="none"), rtol=0, atol=0)
    for module in b_modules:
        torch.testing.assert_close(module(x), F.gelu(x, approximate="tanh"), rtol=0, atol=0)
    configure(a, selection=GELU_FLAX_TANH_EAGER)
    assert activations(b) == b_modules
    configure(a, selection=GELU_ERF_TORCH)
    for module in activations(a):
        torch.testing.assert_close(module(x), F.gelu(x, approximate="none"), rtol=0, atol=0)


@pytest.mark.parametrize("gelu", [GELU_FLAX_TANH_EAGER, GELU_TANH_TORCH, GELU_ERF_TORCH])
@pytest.mark.parametrize("glu", [GLU_PRODUCT_EAGER, GLU_PRODUCT_COMPILE])
def test_config_save_load_validate_and_inspection(tmp_path, gelu, glu):
    operators = operators_to_dicts(
        {
            "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
            "gelu": gelu,
            "glu": glu,
        }
    )
    config = ActionFlowConfig(
        understander_backend="paligemma",
        operators=operators,
    )
    config.save_pretrained(tmp_path)
    restored = ActionFlowConfig.from_pretrained(tmp_path)
    assert restored.operator("gelu") == gelu
    assert restored.operator("glu") == glu
    assert restored.operator("mot_attention") == ATTENTION_SCALED_DOT_PRODUCT_SDPA
    assert _checkpoint_summary(tmp_path)["operators"]["gelu"] == gelu.to_dict()
    assert _checkpoint_summary(tmp_path)["operators"]["glu"] == glu.to_dict()

    model_config = {
        "model": {
            "model_type": "layerwise",
            "generator_core": "action_flow",

            "understander_backend": "paligemma",
            "visual_memory": {"type": "native"},
            "state_input_mode": "und",
            "operators": operators,
        }
    }
    report = validate_config_bundle(model_config=model_config)
    assert not report.errors, report.errors
    gelu_suffix = f"_gelu_{gelu.numerics}" if gelu.numerics != GELU_FLAX_TANH_EAGER.numerics else ""
    path = tmp_path / f"enactive_layerwise__paligemma_action_native_und_state{gelu_suffix}.yaml"
    path.write_text(yaml.safe_dump(model_config))
    assert model_config_filename_errors(path, model_config) == ()
    summary = _summarize_yaml("models", path)
    assert summary["operators"]["gelu"] == gelu.to_dict()
    assert summary["operators"]["glu"] == glu.to_dict()


def test_default_selections_and_unknown_choices_are_rejected():
    config = ActionFlowConfig()
    assert config.operator("gelu") == GELU_FLAX_TANH_EAGER
    assert config.operator("glu") == GLU_PRODUCT_EAGER
    assert normalize_optional_operator_selection("gelu", GELU_ERF_TORCH.to_dict()) == GELU_ERF_TORCH
    assert normalize_optional_operator_selection("glu", GLU_PRODUCT_COMPILE.to_dict()) == GLU_PRODUCT_COMPILE
    with pytest.raises(ValueError, match="must be explicit"):
        normalize_optional_operator_selection("gelu", None)
    with pytest.raises(ValueError, match="Unsupported operators.gelu"):
        _pi_gelu_class({"numerics": "auto", "backend": "torch_gelu"})
    with pytest.raises(ValueError, match="Unsupported operators.glu"):
        normalize_optional_operator_selection("glu", {"numerics": "auto", "backend": "torch_eager"})


@pytest.mark.parametrize("gelu", [GELU_TANH_TORCH, GELU_ERF_TORCH])
def test_backend_without_selected_activation_rejects_nondefault_arithmetic(gelu):
    from enactive.modeling.components.vlm.base import VLMBackend

    with pytest.raises(ValueError, match="does not support operators.gelu"):
        VLMBackend().configure_pi_model_numerics(
            torch.nn.Module(),
            generator_model=None,
            operators={"gelu": gelu},
        )


def test_public_lockstep_cli_accepts_explicit_operator_mapping(monkeypatch):
    from cli.commands import openpi
    from tools.openpi import run_openpi_pi05_lockstep as runner

    repo = Path(__file__).resolve().parents[2]

    def parse_command(args, command, **kwargs):
        monkeypatch.setattr(sys, "argv", [str(argument) for argument in command[1:]])
        return runner.parse_args().expected_operators

    monkeypatch.setattr(openpi, "run_process", parse_command)
    parser = build_parser()
    command = ["--repo", str(repo), "openpi", "train-lockstep", "--enactive-checkpoint", "unused"]
    selected = openpi.train_lockstep(parser.parse_args(command))
    assert selected["mot_attention"] == ATTENTION_SCALED_DOT_PRODUCT_SDPA.to_dict()
    assert selected["vision_attention"] == VISION_ATTENTION_INPUT_DTYPE_EAGER.to_dict()
    assert selected["gelu"] == GELU_FLAX_TANH_EAGER.to_dict()
    assert selected["glu"] == GLU_PRODUCT_EAGER.to_dict()
    explicit = {**selected, "gelu": GELU_ERF_TORCH.to_dict()}
    overridden = parser.parse_args([*command, "--expected-operators", json.dumps(explicit)])
    assert openpi.train_lockstep(overridden) == explicit


@pytest.mark.parametrize("runner", ["run_openpi_pi05_lockstep", "run_enactive_pi05_fsdp_trainer_lockstep"])
def test_lockstep_consumers_accept_explicit_operator_mapping(monkeypatch, runner):
    from importlib import import_module

    module = import_module(f"tools.openpi.{runner}")
    required = ["--enactive-checkpoint", "--runtime-config"]
    if runner == "run_openpi_pi05_lockstep":
        required += [
            "--openpi-root",
            "--openpi-python",
            "--enactive-python",
            "--base-params",
            "--assets-dir",
            "--accelerate-config",
            "--workspace",
        ]
    else:
        required += ["--exchange-dir", "--output-dir"]
    default_operators = operators_to_dicts(
        {
            "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
            "gelu": GELU_FLAX_TANH_EAGER,
            "glu": GLU_PRODUCT_EAGER,
        }
    )
    pairs = [(option, "unused") for option in required]
    pairs.append(("--expected-operators", json.dumps(default_operators)))
    argv = [runner, *(item for pair in pairs for item in pair)]
    monkeypatch.setattr(sys, "argv", argv)
    assert module.parse_args().expected_operators["gelu"] == GELU_FLAX_TANH_EAGER.to_dict()
    overridden_operators = dict(default_operators)
    overridden_operators["gelu"] = GELU_ERF_TORCH.to_dict()
    monkeypatch.setattr(
        sys,
        "argv",
        [*argv[:-1], json.dumps(overridden_operators)],
    )
    assert module.parse_args().expected_operators["gelu"] == GELU_ERF_TORCH.to_dict()
