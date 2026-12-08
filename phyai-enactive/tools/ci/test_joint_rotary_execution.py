"""Capability-selected rotary joining preserves loss gradients and module ownership."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from enactive.modeling.components.vlm.language_arithmetic import RotaryEmbeddingWithPositions
from enactive.modeling.ops.arithmetic_spec import (
    ROTARY_FP32_COMPILE,
    ROTARY_FP32_COMPILE_STATIC,
    ROTARY_PROVIDER_INHERIT,
)
from tools.ci.test_joint_training_attention import _to_device
from tools.ci.test_pi_mixed_precision_contract import joint_batch, tiny_joint_model
from tools.ci.test_joint_training_attention_fsdp import fsdp_process_group  # noqa: F401


@pytest.fixture(autouse=True)
def isolated_compiler_specializations():
    # Each precision/implementation case represents an independent configured
    # run. Do not exhaust the JIT specialization limit through unrelated cases.
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
                reason="Explicit opt-in and allocated CUDA required",
            ),
        ),
    ],
)
@pytest.mark.parametrize("mixed", [False, True], ids=["fp32", "selective-bf16"])
@pytest.mark.parametrize(
    "rotary",
    [ROTARY_PROVIDER_INHERIT, ROTARY_FP32_COMPILE, ROTARY_FP32_COMPILE_STATIC],
    ids=["inherit", "compile", "compile_static"],
)
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("warm_compiler", [False, True], ids=["cold-compiler", "warm-compiler"])
def test_joint_rotary_real_loss_and_gradients(rotary, checkpointing, mixed, device, warm_compiler):
    model = tiny_joint_model(mixed=mixed)
    model.config.apply_operators_override({"rotary_embedding": rotary})
    model._configure_pi_model_numerics()
    model.config.apply_training_attention_override("joint")
    model.generator.flow_model.config.training_attention_execution = "joint"
    flow = model.generator.flow_model
    flow.gradient_checkpointing = checkpointing
    flow.gradient_checkpointing_kwargs = {"use_reentrant": False}
    torch.nn.init.normal_(flow.action_out_proj.weight, std=0.1)
    for projections in (flow.adarms_input_proj, flow.adarms_post_proj):
        for projection in projections:
            torch.nn.init.normal_(projection.weight, std=0.02)
    model = model.to(device)
    candidate = deepcopy(model)
    batch = _to_device(joint_batch(), torch.device(device))
    results, counts, boundaries = [], [], []
    for model_index, current in enumerate((model, candidate)):
        # Independent runs must start from equivalent compiler state. Dynamic
        # RoPE specialization can change FP32 rounding between the first and
        # subsequent executions even when both models use the baseline path.
        torch.compiler.reset()
        owner = current.generator.flow_model
        decoder = owner._decoder()
        entered, handles = [], []
        for role, layers in (
            ("prefix", decoder.layers(owner._ensure_bound())),
            ("suffix", decoder.layers(owner.generator_model)),
        ):
            for index, layer in enumerate(layers):
                handles.append(
                    layer.register_forward_pre_hook(
                        lambda module, args, key=(role, index), calls=entered: calls.append(key)
                    )
                )
        # Keep topology/configuration identical; disable only the optimization
        # on the baseline instance, including backward recomputation.
        baseline = (
            patch.object(decoder, "join_rotary_embeddings", return_value=None) if model_index == 0 else nullcontext()
        )
        with baseline:
            if warm_compiler:
                current(**batch)["loss"].backward()
                current.zero_grad(set_to_none=True)
                entered.clear()
            with patch.object(decoder, "apply_rotary", wraps=decoder.apply_rotary) as observed:
                output = current(**batch)
                output["loss"].backward()
                counts.append(observed.call_count)
        for handle in handles:
            handle.remove()
        boundaries.append(entered)
        results.append(
            (
                output["loss"].detach(),
                {
                    name: (parameter.dtype, None if parameter.grad is None else parameter.grad.clone())
                    for name, parameter in current.named_parameters()
                },
            )
        )
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][1].keys() == results[1][1].keys()
    for name, (dtype, grad) in results[0][1].items():
        other_dtype, other_grad = results[1][1][name]
        assert dtype == other_dtype
        if grad is None:
            assert other_grad is None, name
        else:
            torch.testing.assert_close(grad, other_grad, rtol=0, atol=0, msg=name)
    assert boundaries[0] == boundaries[1]
    bf16_projections = mixed or (
        torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.bfloat16
    )
    if rotary == ROTARY_PROVIDER_INHERIT or (
        rotary == ROTARY_FP32_COMPILE and not checkpointing and bf16_projections
    ):
        assert counts[0] == 2 * counts[1] and counts[1] > 0
    else:
        assert counts[0] == counts[1] and counts[0] > 0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
                reason="Explicit opt-in and allocated CUDA required",
            ),
        ),
    ],
)
@pytest.mark.parametrize("warm_compiler", [False, True], ids=["cold-compiler", "warm-compiler"])
def test_joint_rotary_autocast_uses_actual_projection_dtype(device, warm_compiler):
    # FP32 parameters with BF16 autocast must keep the eligible optimization;
    # a parameter-storage check would incorrectly disable this combination.
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        test_joint_rotary_real_loss_and_gradients(
            ROTARY_FP32_COMPILE, False, False, device, warm_compiler
        )


def _capability_fixture():
    model = tiny_joint_model(mixed=False)
    model.config.apply_operators_override({"rotary_embedding": ROTARY_PROVIDER_INHERIT})
    model._configure_pi_model_numerics()
    owner = model.generator.flow_model
    decoder = owner._decoder()
    prefix_model, suffix_model = owner._ensure_bound(), owner.generator_model
    layers = tuple(zip(decoder.layers(prefix_model), decoder.layers(suffix_model), strict=True))
    positions = (torch.tensor([[0, 2, 9]]), torch.tensor([[10, 14]]))
    embeddings = [
        decoder.rotary_embeddings(language, torch.randn(1, ids.shape[1], 16), ids)
        for language, ids in zip((prefix_model, suffix_model), positions, strict=True)
    ]
    return decoder, layers, embeddings


def test_joined_positions_preserve_original_ids_and_arithmetic_without_brand_identity():
    decoder, layers, embeddings = _capability_fixture()
    # Capability selection is independent of old arithmetic-installation flags.
    for pair in layers:
        for layer in pair:
            del layer.self_attn._enactive_pi05_jax_numerics
    joined = decoder.join_rotary_embeddings(*embeddings, layer_pairs=layers)
    assert joined is not None
    assert joined.spec == embeddings[0].spec == embeddings[1].spec
    torch.testing.assert_close(joined.position_ids, torch.tensor([[0, 2, 9, 10, 14]]), rtol=0, atol=0)
    for index in range(2):
        torch.testing.assert_close(
            joined[index], torch.cat([value[index] for value in embeddings], dim=1), rtol=0, atol=0
        )


def test_rotary_capability_uses_adapter_projection_paths():
    decoder, layers, embeddings = _capability_fixture()
    for pair in layers:
        for layer in pair:
            attention = layer.self_attn
            attention.custom_query = attention.q_proj
            attention.custom_key = attention.k_proj
            del attention.q_proj, attention.k_proj
    decoder.q_proj_path = "self_attn.custom_query"
    decoder.k_proj_path = "self_attn.custom_key"
    assert decoder.join_rotary_embeddings(*embeddings, layer_pairs=layers) is not None
    layers[-1][1].self_attn.custom_key.out_features *= 2
    assert decoder.join_rotary_embeddings(*embeddings, layer_pairs=layers) is None


@pytest.mark.parametrize(
    "mismatch",
    [
        "missing_spec",
        "frequency_base",
        "frequency_arithmetic",
        "layout",
        "head_dim",
        "query_heads",
        "implementation",
        "position_dtype",
        "position_batch",
        "position_device",
        "embedding_dtype",
        "embedding_width",
        "ordinary_tuple",
        "empty_layers",
    ],
)
def test_joint_rotary_capability_rejects_incompatible_streams(mismatch):
    decoder, layers, embeddings = _capability_fixture()
    assert decoder.join_rotary_embeddings(*embeddings, layer_pairs=layers) is not None
    attention = layers[-1][1].self_attn  # Validate all layers, not only the first pair.
    if mismatch == "missing_spec":
        del attention._enactive_rotary_embedding_spec
    elif mismatch in {"frequency_base", "frequency_arithmetic", "layout"}:
        value = 20_000.0 if mismatch == "frequency_base" else "different"
        attention._enactive_rotary_embedding_spec = replace(
            attention._enactive_rotary_embedding_spec, **{mismatch: value}
        )
    elif mismatch == "head_dim":
        attention.head_dim *= 2
    elif mismatch == "query_heads":
        attention.q_proj.out_features *= 2
    elif mismatch == "implementation":
        attention._enactive_rotary_embedding = ROTARY_FP32_COMPILE
    elif mismatch.startswith("position_"):
        positions = embeddings[1].position_ids
        positions = {
            "position_dtype": lambda: positions.to(torch.int32),
            "position_batch": lambda: positions.expand(2, -1),
            "position_device": lambda: positions.to("meta"),
        }[mismatch]()
        embeddings[1] = replace(embeddings[1], position_ids=positions)
    elif mismatch.startswith("embedding_"):
        values = tuple(
            value.to(torch.bfloat16) if mismatch == "embedding_dtype" else value[..., :1] for value in embeddings[1]
        )
        embeddings[1] = replace(embeddings[1], values=values)
    elif mismatch == "ordinary_tuple":
        embeddings[1] = tuple(embeddings[1])
    elif mismatch == "empty_layers":
        layers = ()
    assert decoder.join_rotary_embeddings(*embeddings, layer_pairs=layers) is None


def test_joined_rotary_metadata_survives_fsdp_recursive_cast():
    from torch.distributed.utils import _apply_to_tensors

    decoder, layers, embeddings = _capability_fixture()

    def cast(value):
        return value.to(torch.bfloat16) if value.is_floating_point() else value

    converted = [_apply_to_tensors(cast, value) for value in embeddings]
    joined = decoder.join_rotary_embeddings(*converted, layer_pairs=layers)
    assert isinstance(joined, RotaryEmbeddingWithPositions)
    assert joined.spec == embeddings[0].spec
    assert all(value.dtype == torch.bfloat16 for value in joined)
    assert joined.position_ids.dtype == torch.int64


def _four_step_case(monkeypatch, device, world_size, rank, output, rotary):
    from tools.ci import test_matched_stage1_fsdp_contract as contract

    original = contract._template

    def template():
        model = original()
        model.config.apply_operators_override({"rotary_embedding": rotary})
        model._configure_pi_model_numerics()
        return model

    observed = {"baseline": [], "candidate": []}

    def factory(model, *, baseline=False):
        model.config.apply_training_attention_override("joint")
        model.generator.flow_model.config.training_attention_execution = "joint"
        decoder = model.generator.flow_model._decoder()
        if baseline:
            monkeypatch.setattr(decoder, "join_rotary_embeddings", lambda *args, **kwargs: None)
        calls = []
        apply = decoder.apply_rotary

        def observe(*args, **kwargs):
            calls.append(1)
            return apply(*args, **kwargs)

        monkeypatch.setattr(decoder, "apply_rotary", observe)
        observed["baseline" if baseline else "candidate"].append(calls)
        return contract._PreparedPolicy(model, fsdp_wrap_strategy="flow_grouped_preserve_clip")

    monkeypatch.setattr(contract, "_template", template)
    _, _, report = contract._run_case(
        device,
        world_size,
        rank,
        grouped_factory=factory,
        output_root=output,
        reduction_strategy="logical_groups",
        baseline_factory=lambda model: factory(model, baseline=True),
    )
    counts = {key: sum(map(len, values)) for key, values in observed.items()}
    assert counts["baseline"] == 2 * counts["candidate"] and counts["candidate"] > 0, counts
    report["rotary_calls"] = counts
    report["rotary_operator"] = rotary.to_dict()
    assert report["passed"] and len(report["steps"]) == 4
    (output / f"joint-rotary-rank-{rank}.json").write_text(json.dumps(report, indent=2) + "\n")


@pytest.mark.parametrize(
    "rotary",
    [ROTARY_PROVIDER_INHERIT, ROTARY_FP32_COMPILE],
    ids=["inherit", "compile"],
)
def test_joint_rotary_cpu_four_updates(monkeypatch, tmp_path, rotary):
    pytest.importorskip("rlinf")
    assert not dist.is_initialized()
    monkeypatch.setenv("LOCAL_RANK", "0")
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1, timeout=timedelta(minutes=5)
    )
    try:
        _four_step_case(monkeypatch, torch.device("cpu"), 1, 0, tmp_path, rotary)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1" or not torch.cuda.is_available(),
    reason="Explicit opt-in and multiple allocated CUDA devices required",
)
@pytest.mark.parametrize(
    "rotary",
    [ROTARY_PROVIDER_INHERIT, ROTARY_FP32_COMPILE],
    ids=["inherit", "compile"],
)
def test_joint_rotary_cuda_four_updates_and_resume(monkeypatch, tmp_path, fsdp_process_group, rotary):  # noqa: F811
    pytest.importorskip("rlinf")
    world_size, rank, _, device = fsdp_process_group
    assert world_size >= 2
    output = Path(os.environ.get("ENACTIVE_FSDP_TEST_REPORT_DIR", str(tmp_path)))
    output = output / rotary
    output.mkdir(parents=True, exist_ok=True)
    _four_step_case(monkeypatch, device, world_size, rank, output, rotary)
