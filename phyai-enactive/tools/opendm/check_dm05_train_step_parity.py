#!/usr/bin/env python3
"""Lockstep one tiny official OpenDM and Enactive DM0.5 training step.

The official and Enactive stages run in separate Python environments. They
exchange only a fixed NPZ fixture, a tiny safetensors checkpoint, and NPZ/JSON
reports under ``--work-dir``. The external OpenDM checkout is a read-only
parity reference; no Enactive runtime path imports it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OFFICIAL_COMMIT = "c4762fed95e430bf14e86beed73166b8dd18b094"
FIXTURE_CONTRACT = "enactive.opendm.dm05.tiny-training-input.v1"
OFFICIAL_OUTPUT_CONTRACT = "enactive.opendm.dm05.official-training-output.v1"
ENACTIVE_OUTPUT_CONTRACT = "enactive.opendm.dm05.enactive-training-output.v1"

OFFICIAL_PARAMETERS = (
    "model.action_in_proj.weight",
    "model.action_out_proj.weight",
    "model.time_mlp_in.weight",
    "model.action_expert.layers.0.self_attn.q_proj.weight",
    "model.vlm.model.language_model.layers.0.self_attn.q_proj.weight",
)
ENACTIVE_PARAMETERS = (
    "generator.flow_model.action_in_proj.weight",
    "generator.flow_model.action_out_proj.weight",
    "generator.flow_model.action_time_mlp_in.weight",
    "generator.flow_model.generator_model.layers.0.self_attn.q_proj.weight",
    "understander.model.language_model.layers.0.self_attn.q_proj.weight",
)
STAGE_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "token_type_ids",
    "actions",
    "action_mask",
    "noise",
    "time",
    "prefix_attention_allowed",
    "suffix_attention_allowed",
    "noisy_trajectory",
    "prefix_embeddings",
    "prefix_q_proj",
    "action_features",
    "adarms_cond",
    "suffix_q_proj",
    "suffix_out",
    "pred_velocity",
    "target_velocity",
    "loss_terms",
    "loss_per_sample",
    "loss",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an official OpenDM vs Enactive tiny DM0.5 training-step lockstep."
    )
    parser.add_argument(
        "--stage",
        choices=("orchestrate", "official", "enactive", "compare"),
        default="orchestrate",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--work-dir",
        default="outputs/parity/opendm_dm05_tiny_train_step",
    )
    parser.add_argument(
        "--official-root",
        default=os.environ.get("ENACTIVE_OPENDM_PARITY_ROOT"),
    )
    parser.add_argument(
        "--official-python",
        default=os.environ.get("ENACTIVE_OPENDM_PARITY_PYTHON"),
    )
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    return parser.parse_args()


def _paths(work_dir: str | Path) -> dict[str, Path]:
    root = Path(work_dir).expanduser().resolve()
    return {
        "root": root,
        "fixture": root / "fixture.npz",
        "checkpoint": root / "official_tiny_checkpoint",
        "official": root / "official_output.npz",
        "enactive": root / "enactive_output.npz",
        "report": root / "report.json",
    }


def _np(tensor) -> np.ndarray:
    return tensor.detach().cpu().float().numpy()


def _fixture_arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20260908)
    actions = rng.normal(0.0, 0.35, size=(2, 3, 4)).astype(np.float32)
    action_mask = np.zeros_like(actions, dtype=np.bool_)
    action_mask[0, :, :3] = True
    action_mask[1, :2, :3] = True
    actions[~action_mask] = 0.0
    input_ids = np.asarray(
        [[11, 12, 13, 14, 15, 16], [21, 22, 23, 24, 0, 0]],
        dtype=np.int64,
    )
    attention_mask = input_ids != 0
    position_ids = np.maximum(attention_mask.cumsum(axis=1) - 1, 0).astype(np.int64)
    return {
        "contract": np.asarray(FIXTURE_CONTRACT),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": np.zeros((2, 6), dtype=np.int64),
        "position_ids": position_ids,
        "actions": actions,
        "action_mask": action_mask,
        "noise": rng.normal(0.0, 1.0, size=(2, 3, 4)).astype(np.float32),
        "time": np.asarray([0.23, 0.79], dtype=np.float32),
    }


def _load_fixture(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        contract = str(data["contract"].item())
        if contract != FIXTURE_CONTRACT:
            raise ValueError(f"Unsupported fixture contract: {contract!r}")
        return {key: np.asarray(data[key]) for key in data.files}


def _configure_torch(torch) -> None:
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def _capture_output(captures: dict[str, object], name: str, *, transform=None):
    def hook(_module, _inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        if transform is not None:
            value = transform(value)
        captures.setdefault(name, value.detach())

    return hook


def _attention_allowed(mask):
    import torch

    if mask is None:
        raise AssertionError("Expected an explicit attention mask in the tiny parity fixture")
    if mask.ndim == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    if mask.dtype == torch.bool:
        return mask.detach()
    return (mask == 0).detach()


def _official_stage(args: argparse.Namespace) -> None:
    import torch
    from transformers import Gemma3Config, Gemma3TextConfig, SiglipVisionConfig
    from transformers import __version__ as transformers_version

    from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration

    _validate_official_checkout(args)
    _configure_torch(torch)
    paths = _paths(args.work_dir)
    paths["root"].mkdir(parents=True, exist_ok=True)
    fixture = _fixture_arrays()
    np.savez_compressed(paths["fixture"], **fixture)

    torch.manual_seed(314159)
    shared = {
        "vocab_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 64,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "attention_dropout": 0.0,
    }
    text_config = Gemma3TextConfig(
        hidden_size=32,
        intermediate_size=64,
        **shared,
    )
    action_config = Gemma3TextConfig(
        hidden_size=16,
        intermediate_size=48,
        **shared,
    )
    vision_config = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        image_size=16,
        patch_size=8,
    )
    vlm_config = Gemma3Config(
        text_config=text_config,
        vision_config=vision_config,
        mm_tokens_per_image=4,
        boi_token_index=120,
        eoi_token_index=121,
        image_token_index=122,
    )
    config = DM05Config(
        vlm_config=vlm_config,
        action_config=action_config,
        action_dim=4,
        chunk_size=3,
        precision_policy="fp32_mixed",
    )
    model = DM05ForConditionalGeneration(config).float().train()
    model.set_attention_implementation(
        llm_attn_implementation="eager",
        vision_attn_implementation="eager",
        action_attn_implementation="eager",
        bf16=False,
    )
    paths["checkpoint"].mkdir(parents=True, exist_ok=True)
    model.save_pretrained(paths["checkpoint"], safe_serialization=True)

    input_ids = torch.from_numpy(fixture["input_ids"]).long()
    attention_mask = torch.from_numpy(fixture["attention_mask"]).bool()
    token_type_ids = torch.from_numpy(fixture["token_type_ids"]).long()
    actions = torch.from_numpy(fixture["actions"]).float()
    action_mask = torch.from_numpy(fixture["action_mask"]).bool()
    noise = torch.from_numpy(fixture["noise"]).float()
    time = torch.from_numpy(fixture["time"]).float()

    captures: dict[str, torch.Tensor] = {}

    def capture_prefix_attention(_module, _positional, keyword):
        captures.setdefault(
            "prefix_attention_allowed_raw",
            _attention_allowed(keyword["attention_mask"]),
        )

    handles = [
        model.model.vlm.model.language_model.embed_tokens.register_forward_hook(
            _capture_output(captures, "prefix_embeddings")
        ),
        model.model.vlm.model.language_model.layers[0].self_attn.q_proj.register_forward_hook(
            _capture_output(captures, "prefix_q_proj")
        ),
        model.model.vlm.model.language_model.layers[0].self_attn.register_forward_pre_hook(
            capture_prefix_attention,
            with_kwargs=True,
        ),
        model.model.action_expert.layers[0].self_attn.q_proj.register_forward_hook(
            _capture_output(captures, "suffix_q_proj")
        ),
    ]

    original_action_input_proj = model._action_input_proj
    original_build_adarms_cond = model._build_adarms_cond
    original_suffix_forward = model._suffix_forward
    original_action_output_proj = model._action_output_proj
    original_action_attention = model.model.action_expert._attn_fn

    def capture_action_input(value):
        captures.setdefault("noisy_trajectory", value.detach())
        output = original_action_input_proj(value)
        captures.setdefault("action_features", output.detach())
        return output

    def capture_adarms(value):
        output = original_build_adarms_cond(value)
        captures.setdefault("adarms_cond", output.detach())
        return output

    def capture_suffix(*call_args, **call_kwargs):
        output = original_suffix_forward(*call_args, **call_kwargs)
        captures.setdefault("suffix_out", output.detach())
        return output

    def capture_action_output(value):
        output = original_action_output_proj(value)
        captures.setdefault("pred_velocity", output.detach())
        return output

    def capture_action_attention(query, key, value, attention_mask, layer):
        captures.setdefault("suffix_attention_allowed", _attention_allowed(attention_mask))
        return original_action_attention(query, key, value, attention_mask, layer)

    model._action_input_proj = capture_action_input
    model._build_adarms_cond = capture_adarms
    model._suffix_forward = capture_suffix
    model._action_output_proj = capture_action_output
    model.model.action_expert._attn_fn = capture_action_attention

    original_randn_like = torch.randn_like
    original_beta_sample = torch.distributions.Beta.sample
    calls = {"noise": 0, "time": 0}

    def fixed_randn_like(value, *unused_args, **unused_kwargs):
        calls["noise"] += 1
        if tuple(value.shape) != tuple(noise.shape):
            raise AssertionError(f"Unexpected randn_like shape: {tuple(value.shape)}")
        return noise.to(device=value.device, dtype=value.dtype).clone()

    def fixed_beta_sample(_distribution, sample_shape=torch.Size()):
        calls["time"] += 1
        if tuple(sample_shape) != (actions.shape[0],):
            raise AssertionError(f"Unexpected Beta sample shape: {tuple(sample_shape)}")
        raw = (time - 0.001) / 0.999
        return raw.clone()

    torch.randn_like = fixed_randn_like
    torch.distributions.Beta.sample = fixed_beta_sample
    try:
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=None,
            token_type_ids=token_type_ids,
            action=actions,
            action_mask=action_mask,
        )
    finally:
        torch.randn_like = original_randn_like
        torch.distributions.Beta.sample = original_beta_sample
        model._action_input_proj = original_action_input_proj
        model._build_adarms_cond = original_build_adarms_cond
        model._suffix_forward = original_suffix_forward
        model._action_output_proj = original_action_output_proj
        model.model.action_expert._attn_fn = original_action_attention
        for handle in handles:
            handle.remove()
    if calls != {"noise": 1, "time": 1}:
        raise AssertionError(f"Official stochastic patch call mismatch: {calls}")
    captures["prefix_attention_allowed"] = captures["prefix_attention_allowed_raw"] & attention_mask[:, :, None]
    output.loss.backward()

    pred_velocity = captures["pred_velocity"]
    target_velocity = noise - actions
    loss_terms = (pred_velocity.float() - target_velocity.float()).square()
    mask_f = action_mask.float()
    loss_per_sample = (loss_terms * mask_f).sum((1, 2)) / mask_f.sum((1, 2))
    named = dict(model.named_parameters())
    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray(OFFICIAL_OUTPUT_CONTRACT),
        "source_commit": np.asarray(OFFICIAL_COMMIT),
        "input_ids": fixture["input_ids"],
        "attention_mask": fixture["attention_mask"],
        "position_ids": fixture["position_ids"],
        "token_type_ids": fixture["token_type_ids"],
        "actions": fixture["actions"],
        "action_mask": fixture["action_mask"],
        "noise": fixture["noise"],
        "time": fixture["time"],
        "target_velocity": _np(target_velocity),
        "loss_terms": _np(loss_terms),
        "loss_per_sample": _np(loss_per_sample),
        "loss": np.asarray(float(output.loss.detach()), dtype=np.float64),
        "torch_version": np.asarray(torch.__version__),
        "transformers_version": np.asarray(transformers_version),
    }
    arrays.update({name: _np(value) for name, value in captures.items()})
    for index, name in enumerate(OFFICIAL_PARAMETERS):
        parameter = named[name]
        arrays[f"param_{index}"] = _np(parameter)
        arrays[f"grad_{index}"] = _np(parameter.grad)
    np.savez_compressed(paths["official"], **arrays)


def _enactive_stage(args: argparse.Namespace) -> None:
    import torch
    from transformers import BatchFeature
    from transformers import __version__ as transformers_version

    from enactive.modeling.models.common.attention import SDPAMask
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.ops.attention_spec import VISION_ATTENTION_PROVIDER_EAGER
    from tools.opendm.convert_dm05_to_pi import build_pi_import_config, load_mapped_source_weights

    _configure_torch(torch)
    paths = _paths(args.work_dir)
    fixture = _load_fixture(paths["fixture"])
    source_config = json.loads((paths["checkpoint"] / "config.json").read_text(encoding="utf-8"))
    config = build_pi_import_config(
        source_config=source_config,
        source_path=str(paths["checkpoint"]),
        processor_path=None,
        torch_dtype=torch.float32,
        vision_attention=VISION_ATTENTION_PROVIDER_EAGER.to_dict(),
    )
    config.vlm_config["processor_path"] = None
    config.dit_config["generator_cfg"]["rtc_training_max_delay_steps"] = 0
    model = LayerwiseModel(config).float().train()
    load_mapped_source_weights(model, paths["checkpoint"], torch_dtype=torch.float32)

    input_ids = torch.from_numpy(fixture["input_ids"]).long()
    attention_mask = torch.from_numpy(fixture["attention_mask"]).bool()
    position_ids = torch.from_numpy(fixture["position_ids"]).long()
    actions = torch.from_numpy(fixture["actions"]).float()
    action_mask = torch.from_numpy(fixture["action_mask"]).bool()
    noise = torch.from_numpy(fixture["noise"]).float()
    time = torch.from_numpy(fixture["time"]).float()

    captures: dict[str, torch.Tensor] = {}
    flow_model = model.generator.flow_model
    handles = [
        model.understander.model.language_model.embed_tokens.register_forward_hook(
            _capture_output(captures, "prefix_embeddings")
        ),
        model.understander.model.language_model.layers[0].self_attn.q_proj.register_forward_hook(
            _capture_output(captures, "prefix_q_proj")
        ),
        flow_model.generator_model.layers[0].self_attn.q_proj.register_forward_hook(
            _capture_output(captures, "suffix_q_proj")
        ),
    ]
    original_build_action_gen = flow_model._build_action_gen
    original_read_suffix = flow_model._read_suffix
    original_project_action_output = flow_model._project_action_output
    original_prefix_attention = flow_model._prefix_attention
    original_suffix_attention = flow_model._suffix_attention

    def capture_action_gen(noisy_actions, flow_time):
        captures.setdefault("noisy_trajectory", noisy_actions.detach())
        action_features, adarms_cond = original_build_action_gen(noisy_actions, flow_time)
        captures.setdefault("action_features", action_features.detach())
        captures.setdefault("adarms_cond", adarms_cond.detach())
        return action_features, adarms_cond

    def capture_suffix(*call_args, **call_kwargs):
        output = original_read_suffix(*call_args, **call_kwargs)
        captures.setdefault("suffix_out", output.detach())
        return output

    def capture_action_output(value):
        output = original_project_action_output(value)
        captures.setdefault("pred_velocity", output.detach())
        return output

    def capture_prefix_attention(layer, query, key, value, attention_mask):
        visibility = attention_mask.mask if isinstance(attention_mask, SDPAMask) else attention_mask
        captures.setdefault("prefix_attention_allowed_raw", _attention_allowed(visibility))
        return original_prefix_attention(layer, query, key, value, attention_mask)

    def capture_suffix_attention(layer, query, key, value, attention_mask):
        visibility = attention_mask.mask if isinstance(attention_mask, SDPAMask) else attention_mask
        captures.setdefault("suffix_attention_allowed", _attention_allowed(visibility))
        return original_suffix_attention(layer, query, key, value, attention_mask)

    flow_model._build_action_gen = capture_action_gen
    flow_model._read_suffix = capture_suffix
    flow_model._project_action_output = capture_action_output
    flow_model._prefix_attention = capture_prefix_attention
    flow_model._suffix_attention = capture_suffix_attention
    action_input = BatchFeature(
        {
            "state": torch.zeros((2, 1, 1), dtype=torch.float32),
            "action": actions,
            "action_mask": action_mask,
        }
    )
    try:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            pixel_values=None,
            action_input=action_input,
            noise=noise,
            time=time,
            compute_lm_loss=False,
        )
    finally:
        flow_model._build_action_gen = original_build_action_gen
        flow_model._read_suffix = original_read_suffix
        flow_model._project_action_output = original_project_action_output
        flow_model._prefix_attention = original_prefix_attention
        flow_model._suffix_attention = original_suffix_attention
        for handle in handles:
            handle.remove()
    captures["prefix_attention_allowed"] = captures["prefix_attention_allowed_raw"] & attention_mask[:, :, None]
    outputs["loss"].backward()
    # Diagnostics stores sample 0 for large stages. Reconstruct the full-batch
    # target and losses from the captured model output for objective parity.
    target_velocity = noise - actions
    pred_velocity = captures["pred_velocity"]
    loss_terms = (pred_velocity.float() - target_velocity.float()).square()
    loss_per_sample = outputs["fm_loss_per_sample"]
    named = dict(model.named_parameters())
    arrays: dict[str, np.ndarray] = {
        "contract": np.asarray(ENACTIVE_OUTPUT_CONTRACT),
        "input_ids": fixture["input_ids"],
        "attention_mask": fixture["attention_mask"],
        "position_ids": fixture["position_ids"],
        "token_type_ids": fixture["token_type_ids"],
        "actions": fixture["actions"],
        "action_mask": fixture["action_mask"],
        "noise": fixture["noise"],
        "time": fixture["time"],
        "target_velocity": _np(target_velocity),
        "loss_terms": _np(loss_terms),
        "loss_per_sample": _np(loss_per_sample),
        "loss": np.asarray(float(outputs["loss"].detach()), dtype=np.float64),
        "torch_version": np.asarray(torch.__version__),
        "transformers_version": np.asarray(transformers_version),
    }
    arrays.update({name: _np(value) for name, value in captures.items()})
    for index, name in enumerate(ENACTIVE_PARAMETERS):
        parameter = named[name]
        arrays[f"param_{index}"] = _np(parameter)
        arrays[f"grad_{index}"] = _np(parameter.grad)
    np.savez_compressed(paths["enactive"], **arrays)


def _comparison(expected: np.ndarray, actual: np.ndarray, *, rtol: float, atol: float) -> dict[str, object]:
    if expected.shape != actual.shape:
        return {
            "passed": False,
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
        }
    expected_f64 = expected.astype(np.float64, copy=False)
    actual_f64 = actual.astype(np.float64, copy=False)
    difference = actual_f64 - expected_f64
    expected_norm = float(np.linalg.norm(expected_f64.reshape(-1)))
    difference_norm = float(np.linalg.norm(difference.reshape(-1)))
    return {
        "passed": bool(np.allclose(expected_f64, actual_f64, rtol=rtol, atol=atol)),
        "max_abs": float(np.max(np.abs(difference), initial=0.0)),
        "mean_abs": float(np.mean(np.abs(difference))),
        "relative_l2": difference_norm / (expected_norm if expected_norm else 1.0),
        "expected_shape": list(expected.shape),
        "rtol": rtol,
        "atol": atol,
    }


def _compare_stage(args: argparse.Namespace) -> bool:
    paths = _paths(args.work_dir)
    report: dict[str, object] = {
        "contract": "enactive.opendm.dm05.tiny-training-parity.v1",
        "official_commit": OFFICIAL_COMMIT,
        "rtc_training_max_delay_steps": 0,
        "prefix_attention_scope": "valid query rows; raw backend masks remain in both NPZ artifacts",
        "valid_action_elements_per_sample": [9, 6],
        "valid_prefix_tokens_per_sample": [6, 4],
        "parameter_pairs": [
            {"official": official, "enactive": enactive}
            for official, enactive in zip(OFFICIAL_PARAMETERS, ENACTIVE_PARAMETERS, strict=True)
        ],
        "comparisons": {},
    }
    first_difference = None
    with (
        np.load(paths["official"], allow_pickle=False) as expected,
        np.load(paths["enactive"], allow_pickle=False) as actual,
    ):
        if str(expected["contract"].item()) != OFFICIAL_OUTPUT_CONTRACT:
            raise ValueError("Official output contract mismatch")
        if str(expected["source_commit"].item()) != OFFICIAL_COMMIT:
            raise ValueError("Official output source commit mismatch")
        if str(actual["contract"].item()) != ENACTIVE_OUTPUT_CONTRACT:
            raise ValueError("Enactive output contract mismatch")
        report["environments"] = {
            "official": {
                "torch": str(expected["torch_version"].item()),
                "transformers": str(expected["transformers_version"].item()),
            },
            "enactive": {
                "torch": str(actual["torch_version"].item()),
                "transformers": str(actual["transformers_version"].item()),
            },
        }
        report["losses"] = {
            "official": float(expected["loss"]),
            "enactive": float(actual["loss"]),
            "official_per_sample": np.asarray(expected["loss_per_sample"]).tolist(),
            "enactive_per_sample": np.asarray(actual["loss_per_sample"]).tolist(),
        }
        comparison_keys = list(STAGE_KEYS)
        comparison_keys.extend(f"param_{index}" for index in range(len(OFFICIAL_PARAMETERS)))
        comparison_keys.extend(f"grad_{index}" for index in range(len(OFFICIAL_PARAMETERS)))
        for key in comparison_keys:
            comparison = _comparison(
                np.asarray(expected[key]),
                np.asarray(actual[key]),
                rtol=args.rtol,
                atol=args.atol,
            )
            report["comparisons"][key] = comparison
            if first_difference is None and not comparison["passed"]:
                first_difference = key
    report["first_difference"] = first_difference
    report["passed"] = first_difference is None
    paths["report"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return first_difference is None


def _git_head(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _git_status(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _validate_official_checkout(args: argparse.Namespace) -> Path:
    if not args.official_root:
        raise ValueError(
            "official stage requires --official-root or ENACTIVE_OPENDM_PARITY_ROOT"
        )
    official_root = Path(args.official_root).expanduser().resolve()
    actual_commit = _git_head(official_root)
    if actual_commit != OFFICIAL_COMMIT:
        raise RuntimeError(
            f"Official OpenDM source must be pinned at {OFFICIAL_COMMIT}; got {actual_commit}"
        )
    status = _git_status(official_root)
    if status:
        raise RuntimeError(
            "Official OpenDM parity checkout must be clean; "
            f"git status reported: {status.splitlines()[:10]}"
        )
    return official_root


def _run_stage(python: Path, script: Path, stage: str, args: argparse.Namespace, *, env=None) -> None:
    command = [
        str(python),
        str(script),
        "--stage",
        stage,
        "--work-dir",
        str(Path(args.work_dir).expanduser().resolve()),
        "--official-root",
        str(Path(args.official_root).expanduser().resolve()),
        "--official-python",
        str(Path(args.official_python).expanduser().absolute()),
        "--atol",
        str(args.atol),
        "--rtol",
        str(args.rtol),
    ]
    subprocess.run(command, check=True, env=env)


def _orchestrate(args: argparse.Namespace) -> None:
    if not args.official_root or not args.official_python:
        raise ValueError(
            "orchestrate requires --official-root and --official-python "
            "(or ENACTIVE_OPENDM_PARITY_ROOT and ENACTIVE_OPENDM_PARITY_PYTHON)"
        )
    official_root = _validate_official_checkout(args)
    # Keep the virtualenv executable symlink intact. Resolving it selects the
    # base interpreter and drops the virtualenv's site-packages.
    official_python = Path(args.official_python).expanduser().absolute()
    if not official_python.is_file():
        raise FileNotFoundError(f"Official Python does not exist: {official_python}")
    paths = _paths(args.work_dir)
    paths["root"].mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    official_env = os.environ.copy()
    official_env["PYTHONPATH"] = str(official_root)
    _run_stage(official_python, script, "official", args, env=official_env)
    enactive_env = os.environ.copy()
    enactive_env["PYTHONPATH"] = str(REPO_ROOT)
    _run_stage(Path(sys.executable), script, "enactive", args, env=enactive_env)
    if not _compare_stage(args):
        raise SystemExit(1)


def main() -> None:
    args = parse_args()
    if args.stage == "official":
        _official_stage(args)
    elif args.stage == "enactive":
        _enactive_stage(args)
    elif args.stage == "compare":
        if not _compare_stage(args):
            raise SystemExit(1)
    else:
        _orchestrate(args)


if __name__ == "__main__":
    main()
