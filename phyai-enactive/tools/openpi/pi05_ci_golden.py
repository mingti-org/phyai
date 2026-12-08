#!/usr/bin/env python3
"""Export and validate the compact 20-step OpenPI pi0.5 SDPA CI golden."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any, Mapping

import numpy as np
import yaml

from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.models.common.model_catalog import model_operator_spec
from enactive.modeling.ops.attention_spec import (
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    VISION_ATTENTION_INPUT_DTYPE_EAGER,
)
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from tools.openpi.lockstep_io import (
    COMPACT_FIXTURE_CONTRACT,
    COMPACT_SAMPLE_SIZE,
    FIXTURE_CONTRACT,
    FIXTURE_FIELDS,
    atomic_json,
    atomic_npz,
    compact_array_sample,
    sha256_file,
)


GOLDEN_CONTRACT = "enactive.openpi.pi05.ci-golden.v1"
MINIMUM_STEPS = 20
OFFICIAL_OPENPI_REVISION = "c23745b5ad24e98f66967ea795a07b2588ed6c79"
OFFICIAL_TRAIN_PY_SHA256 = "22f98a06aaa6e68e0f725d727ab95398238d1cae8a46bb94e829f330758a9baf"
PROFILE_NAME = "sdpa"
GOLDEN_DIR = "tools/ci/fixtures/openpi_pi05_sdpa_lockstep_v1"
MODEL_CONFIG_PATH = "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state.yaml"
RUNTIME_CONFIG_PATH = "scripts/configs/runtime/vla__openpi_pi05_libero.yaml"
CONFIG_PATHS = (
    MODEL_CONFIG_PATH,
    "scripts/configs/data/openpi__libero__h10.yaml",
    RUNTIME_CONFIG_PATH,
    "scripts/configs/runtime/accelerate/fsdp_full_shard_g4_limit_all_gathers.yaml",
)
_RECORDED_ENACTIVE_REVISION = "746da103178df1ae2ab4f072b0721619aa7f5dbd"
_RECORDED_CONFIGS = {
    "scripts/configs/data/openpi__libero__h10.yaml":
        "353773ea4ea507b693299849405d351b432cf9bef14b16c3c9fa964000f9a208",
    "scripts/configs/models/enactive_pi__paligemma_native_und_state_pi05_h10_sdpa.yaml":
        "84d49b8d290a5383523e06d3e8017eaaa569615f2f4932b47b6d9315941958d1",
    "scripts/configs/runtime/accelerate/fsdp_full_shard_g4_wrap_gemma_siglip.yaml":
        "04634966cdf729db3f08588a0992542d8f95fbb493af9e5dca19a35a8e47a8a9",
    RUNTIME_CONFIG_PATH: "f7616f432b1dcc2dab1c939cc6d9ba55fce7c423842c6456df16b430cff55ad2",
}


@dataclass(frozen=True)
class GoldenModelSettings:
    operators: dict[str, dict[str, str]]
    training_attention_execution: str


def sdpa_model_settings(repo: Path) -> GoldenModelSettings:
    """Resolve the canonical SDPA recipe with the official converted checkpoint's vision operator."""
    model = yaml.safe_load((repo / MODEL_CONFIG_PATH).read_text(encoding="utf-8"))["model"]
    spec = model_operator_spec(model["model_type"], model["generator_core"])
    selected = normalize_operators(model["operators"], allowed=spec.supported)
    if selected.get("mot_attention") != ATTENTION_SCALED_DOT_PRODUCT_SDPA:
        raise ValueError(f"OpenPI CI requires explicit SDPA MoT attention in {MODEL_CONFIG_PATH}")
    operators = {**spec.default_operators(), "vision_attention": VISION_ATTENTION_INPUT_DTYPE_EAGER, **selected}
    return GoldenModelSettings(
        operators=operators_to_dicts(operators),
        training_attention_execution=normalize_training_attention_execution(model.get("training_attention_execution")),
    )


EXPECTED_FIXTURE_SPEC = {
    "input_ids": ("int64", (256, 968)),
    "attention_mask": ("bool", (256, 968)),
    "position_ids": ("int64", (256, 968)),
    "pixel_values": ("float32", (256, 3, 3, 224, 224)),
    "state": ("float32", (256, 32)),
    "actions": ("float32", (256, 10, 32)),
    "action_mask": ("bool", (256, 10, 32)),
    "noise": ("float32", (256, 10, 32)),
    "time": ("float32", (256,)),
}
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")


def _json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _jsonl(path: Path, *, expected_steps: int) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = [int(record["update_step"]) for record in records]
    expected = list(range(1, expected_steps + 1))
    if steps != expected:
        raise ValueError(f"Expected contiguous steps 1..{expected_steps} in {path}, got {steps}")
    return records


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def _select_mapping(value: Mapping[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {name: value[name] for name in names}


def _sanitized_metrics(records: list[dict[str, Any]], *, official: bool) -> list[dict[str, Any]]:
    names = (
        ("update_step", "state_step", "loss", "grad_norm", "param_norm", "fixture_sha256")
        if official
        else ("update_step", "loss", "grad_norm", "learning_rate")
    )
    return [_select_mapping(record, names) for record in records]


def _milestone_samples(
    workspace: Path,
    *,
    milestones: list[int],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    samples: dict[str, np.ndarray] = {}
    metadata: list[dict[str, Any]] = []
    ignored = {"contract", "update_step", "loss", "grad_norm", "param_norm", "learning_rate"}
    for source in ("official", "enactive"):
        for step in milestones:
            path = workspace / source / f"step-{step:06d}.npz"
            with np.load(path, allow_pickle=False) as archive:
                for tensor_name in sorted(set(archive.files) - ignored):
                    array = np.asarray(archive[tensor_name])
                    indices, values = compact_array_sample(array)
                    prefix = f"milestone__{source}__step_{step:06d}__{tensor_name}"
                    index_key = f"{prefix}__indices"
                    value_key = f"{prefix}__values"
                    samples[index_key] = indices
                    samples[value_key] = values
                    metadata.append(
                        {
                            "source": source,
                            "update_step": step,
                            "tensor": tensor_name,
                            "dtype": str(array.dtype),
                            "shape": list(array.shape),
                            "sha256": _array_sha256(array),
                            "index_key": index_key,
                            "value_key": value_key,
                        }
                    )
    return samples, metadata


def export_golden(
    *,
    repo: Path,
    workspace: Path,
    output_dir: Path,
    replace: bool = False,
    enactive_source_revision: str | None = None,
) -> Path:
    if output_dir.exists() and any(output_dir.iterdir()):
        if not replace:
            raise FileExistsError(f"Golden output directory is not empty: {output_dir}")
        unexpected = sorted(
            child.name for child in output_dir.iterdir() if child.name not in {"manifest.json", "tensors.npz"}
        )
        if unexpected:
            raise ValueError(f"Refusing to replace a golden directory with unexpected files: {unexpected}")
        existing_manifest = output_dir / "manifest.json"
        if not existing_manifest.is_file() or _json_object(existing_manifest).get("profile") != PROFILE_NAME:
            raise ValueError(f"Refusing to replace a golden without the SDPA profile: {output_dir}")
    settings = sdpa_model_settings(repo)
    comparison = _json_object(workspace / "comparison.json")
    if comparison.get("contract") != "enactive.openpi.pi05.fsdp-lockstep-parity.v2":
        raise ValueError("Unsupported lockstep comparison contract")
    if not comparison.get("passed") or not comparison.get("cross_framework_passed"):
        raise ValueError("Only a passed cross-framework lockstep run can become a CI golden")
    num_steps = int(comparison["num_steps"])
    if num_steps < MINIMUM_STEPS:
        raise ValueError(f"CI golden requires at least {MINIMUM_STEPS} steps, got {num_steps}")
    if int(comparison["global_batch_size"]) != 256 or not comparison.get("official_global_batch_contract"):
        raise ValueError("CI golden requires the official global batch size of 256")
    milestones = [int(value) for value in comparison["milestones"]]
    required_milestones = {1, 10, num_steps}
    if not required_milestones.issubset(milestones):
        raise ValueError(f"CI golden milestones must include {sorted(required_milestones)}")

    enactive_complete = _json_object(workspace / "enactive" / "complete.json")
    for field in ("profile", "mot_attention_implementation"):
        if field in enactive_complete and enactive_complete[field] != PROFILE_NAME:
            raise ValueError(f"Enactive lockstep {field} conflicts with SDPA: {enactive_complete[field]!r}")
    actual_operators = enactive_complete.get("operators")
    if actual_operators != settings.operators:
        raise ValueError(
            "Enactive lockstep operators do not match the golden profile: "
            f"profile={settings.operators!r}, run={actual_operators!r}"
        )
    execution = enactive_complete.get("training_attention_execution")
    if execution != settings.training_attention_execution:
        raise ValueError("Enactive lockstep training attention does not match the golden profile")
    official_complete = _json_object(workspace / "official" / "complete.json")
    fixture_contracts = _json_object(workspace / "official" / "fixture_contracts.json")
    official_metrics = _jsonl(workspace / "official" / "metrics.jsonl", expected_steps=num_steps)
    enactive_metrics = _jsonl(workspace / "enactive" / "metrics.jsonl", expected_steps=num_steps)
    if fixture_contracts.get("contract") != COMPACT_FIXTURE_CONTRACT:
        raise ValueError("Official compact fixture evidence is missing")
    if int(fixture_contracts.get("num_steps", -1)) != num_steps:
        raise ValueError("Compact fixture evidence step count does not match the comparison")
    if official_complete.get("openpi_git_head") != OFFICIAL_OPENPI_REVISION:
        raise ValueError("OpenPI source revision does not match the pinned CI reference")
    if official_complete.get("train_py_sha256") != OFFICIAL_TRAIN_PY_SHA256:
        raise ValueError("Official OpenPI train.py hash does not match the pinned CI reference")

    launch_path = workspace / "launch_provenance.json"
    launch = _json_object(launch_path) if launch_path.is_file() else None
    if launch is not None:
        if launch.get("contract") != "enactive.openpi.pi05.lockstep-launch.v1":
            raise ValueError("Unsupported lockstep launch provenance contract")
        if launch.get("enactive_git_status"):
            raise ValueError("A formal CI golden must start from a clean Enactive worktree")
        if launch.get("openpi_git_head") != official_complete["openpi_git_head"]:
            raise ValueError("OpenPI source changed between lockstep launch and completion")
        if launch.get("openpi_train_py_sha256") != official_complete["train_py_sha256"]:
            raise ValueError("OpenPI train.py changed between lockstep launch and completion")
        if launch.get("enactive_git_head") != enactive_complete["xnav_git_head"]:
            raise ValueError("Enactive HEAD changed between lockstep launch and completion")
        if enactive_complete.get("xnav_git_status"):
            raise ValueError("Enactive worktree changed while the lockstep run was active")
        if int(launch.get("num_steps", -1)) != num_steps:
            raise ValueError("Lockstep launch/comparison step counts differ")
        if int(launch.get("global_batch_size", -1)) != 256:
            raise ValueError("Lockstep launch did not use the official global batch contract")
        if [int(value) for value in launch.get("milestones", ())] != milestones:
            raise ValueError("Lockstep launch/comparison milestones differ")
        if launch.get("execution_mode") == "replay":
            raise ValueError("Export requires a live lockstep run")
        if launch.get("expected_operators") != settings.operators:
            raise ValueError("Lockstep launch operators do not match the golden profile")
        runtime_sha256 = sha256_file(repo / "scripts/configs/runtime/vla__openpi_pi05_libero.yaml")
        if launch.get("runtime_config_sha256") != runtime_sha256:
            raise ValueError("OpenPI runtime config changed after lockstep launch")
        accelerate_sha256 = sha256_file(
            repo / "scripts/configs/runtime/accelerate/fsdp_full_shard_g4_limit_all_gathers.yaml"
        )
        if launch.get("accelerate_config_sha256") != accelerate_sha256:
            raise ValueError("OpenPI FSDP config changed after lockstep launch")
    source_revision = enactive_source_revision
    source_basis = "explicit_export_argument" if source_revision else None
    if source_revision is not None and launch is not None and source_revision != launch["enactive_git_head"]:
        raise ValueError("Explicit Enactive revision disagrees with lockstep launch provenance")
    if source_revision is None and launch is not None:
        source_revision = str(launch["enactive_git_head"])
        source_basis = "launch_provenance"
    if source_revision is None:
        if enactive_complete.get("xnav_git_status"):
            raise ValueError(
                "Legacy lockstep completion is dirty; pass its verified launch revision explicitly"
            )
        source_revision = str(enactive_complete["xnav_git_head"])
        source_basis = "completion_metadata"
    if _HEX_40.fullmatch(source_revision) is None:
        raise ValueError(f"Invalid Enactive source revision: {source_revision!r}")

    fixture_sample_path = workspace / "official" / str(fixture_contracts["archive"]["filename"])
    if sha256_file(fixture_sample_path) != fixture_contracts["archive"]["sha256"]:
        raise ValueError("Official compact fixture sample archive hash mismatch")
    combined_samples: dict[str, np.ndarray] = {}
    with np.load(fixture_sample_path, allow_pickle=False) as archive:
        for name in archive.files:
            combined_samples[name] = np.asarray(archive[name])
    milestone_samples, milestone_metadata = _milestone_samples(workspace, milestones=milestones)
    overlap = sorted(set(combined_samples) & set(milestone_samples))
    if overlap:
        raise ValueError(f"Duplicate compact tensor sample keys: {overlap}")
    combined_samples.update(milestone_samples)

    config_hashes = {
        relative: sha256_file(repo / relative)
        for relative in CONFIG_PATHS
    }
    comparison_evidence = _select_mapping(
        comparison,
        (
            "contract",
            "series",
            "cross_framework_series",
            "milestone_reports",
            "strict_passed",
            "cross_framework_passed",
            "passed",
        ),
    )
    manifest = {
        "contract": GOLDEN_CONTRACT,
        "profile": PROFILE_NAME,
        "operators": actual_operators,
        "training_attention_execution": execution,
        "num_steps": num_steps,
        "milestones": milestones,
        "global_batch_size": 256,
        "source": {
            "openpi_git_head": official_complete["openpi_git_head"],
            "openpi_train_py_sha256": official_complete["train_py_sha256"],
            "enactive_git_head": source_revision,
            "enactive_revision_basis": source_basis,
        },
        "configs": config_hashes,
        "official_metrics": _sanitized_metrics(official_metrics, official=True),
        "enactive_metrics": _sanitized_metrics(enactive_metrics, official=False),
        "official_fixture_contracts": fixture_contracts,
        "milestone_tensors": milestone_metadata,
        "comparison": comparison_evidence,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    with TemporaryDirectory(dir=output_dir) as staging:
        staged_dir = Path(staging)
        tensor_archive = staged_dir / "tensors.npz"
        atomic_npz(tensor_archive, combined_samples)
        manifest["tensor_archive"] = {
            "filename": tensor_archive.name,
            "sha256": sha256_file(tensor_archive),
            "keys": sorted(combined_samples),
        }
        staged_manifest = staged_dir / manifest_path.name
        atomic_json(staged_manifest, manifest)
        validate_golden(repo=repo, golden_dir=staged_dir)
        tensor_archive.replace(output_dir / tensor_archive.name)
        staged_manifest.replace(manifest_path)
    return manifest_path


def _validate_fixture_contracts(manifest: dict[str, Any], archive: Mapping[str, np.ndarray]) -> None:
    fixture_contracts = manifest["official_fixture_contracts"]
    if fixture_contracts.get("contract") != COMPACT_FIXTURE_CONTRACT:
        raise ValueError("Invalid compact fixture evidence contract")
    if int(fixture_contracts.get("sample_size", -1)) != COMPACT_SAMPLE_SIZE:
        raise ValueError("Unexpected compact fixture sample size")
    if tuple(fixture_contracts.get("fields", ())) != FIXTURE_FIELDS:
        raise ValueError("Compact fixture field order changed")
    steps = fixture_contracts.get("steps")
    expected_steps = list(range(1, int(manifest["num_steps"]) + 1))
    if [int(step["update_step"]) for step in steps] != expected_steps:
        raise ValueError("Compact fixture steps are not contiguous")
    varying_hashes = {name: set() for name in FIXTURE_FIELDS}
    for step in steps:
        if step.get("contract") != FIXTURE_CONTRACT or int(step.get("global_batch_size", -1)) != 256:
            raise ValueError("Invalid official fixture step contract")
        arrays = step.get("arrays")
        if set(arrays) != set(FIXTURE_FIELDS):
            raise ValueError("Official fixture fields changed")
        update_step = int(step["update_step"])
        for name in FIXTURE_FIELDS:
            expected_dtype, expected_shape = EXPECTED_FIXTURE_SPEC[name]
            item = arrays[name]
            if item.get("dtype") != expected_dtype or tuple(item.get("shape", ())) != expected_shape:
                raise ValueError(f"Official fixture structure changed for {name}: {item}")
            if _HEX_64.fullmatch(str(item.get("sha256"))) is None:
                raise ValueError(f"Invalid official fixture hash for {name} at step {update_step}")
            varying_hashes[name].add(item["sha256"])
            prefix = f"step_{update_step:06d}__{name}"
            index_key = f"{prefix}__indices"
            value_key = f"{prefix}__values"
            indices = np.asarray(archive[index_key])
            values = np.asarray(archive[value_key])
            size = math.prod(expected_shape)
            count = min(COMPACT_SAMPLE_SIZE, size)
            expected_indices = np.unique(np.linspace(0, size - 1, num=count, dtype=np.int64))
            if not np.array_equal(indices, expected_indices):
                raise ValueError(f"Compact sample indices changed for {name} at step {update_step}")
            if str(values.dtype) != expected_dtype or values.shape != indices.shape:
                raise ValueError(f"Compact sample values changed structure for {name} at step {update_step}")
            if np.issubdtype(values.dtype, np.floating) and not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite compact sample for {name} at step {update_step}")
    for name in ("input_ids", "pixel_values", "state", "actions", "noise", "time"):
        if len(varying_hashes[name]) < 2:
            raise ValueError(f"Official fixture {name} did not vary across steps")


def _validate_milestone_samples(manifest: dict[str, Any], archive: Mapping[str, np.ndarray]) -> None:
    expected_sources = {"official", "enactive"}
    expected_steps = set(int(value) for value in manifest["milestones"])
    expected_tensors = {
        f"{kind}_{index}"
        for kind in ("param_before", "param_after", "grad", "optimizer_update", "ema")
        for index in range(5)
    }
    observed = set()
    for item in manifest["milestone_tensors"]:
        source = str(item["source"])
        step = int(item["update_step"])
        tensor = str(item["tensor"])
        if source not in expected_sources or step not in expected_steps or tensor not in expected_tensors:
            raise ValueError(f"Unexpected milestone tensor source/step: {source}/{step}")
        if _HEX_64.fullmatch(str(item.get("sha256"))) is None:
            raise ValueError(f"Invalid milestone tensor hash: {item}")
        indices = np.asarray(archive[item["index_key"]])
        values = np.asarray(archive[item["value_key"]])
        shape = tuple(int(value) for value in item["shape"])
        size = math.prod(shape)
        count = min(COMPACT_SAMPLE_SIZE, size)
        expected_indices = np.unique(np.linspace(0, size - 1, num=count, dtype=np.int64))
        if not np.array_equal(indices, expected_indices):
            raise ValueError(f"Milestone sample indices changed: {item['index_key']}")
        if values.shape != indices.shape or str(values.dtype) != item["dtype"]:
            raise ValueError(f"Milestone sample values changed structure: {item['value_key']}")
        observed.add((source, step, tensor))
    expected = {
        (source, step, tensor)
        for source in expected_sources
        for step in expected_steps
        for tensor in expected_tensors
    }
    if observed != expected:
        raise ValueError(f"Missing milestone tensor groups: {sorted(expected - observed)}")


def _validate_metric_trajectory(
    manifest: dict[str, Any], *, peak_learning_rate: float, warmup_steps: int,
) -> None:
    num_steps = int(manifest["num_steps"])
    expected_steps = list(range(1, num_steps + 1))
    official = manifest["official_metrics"]
    enactive = manifest["enactive_metrics"]
    if [int(record["update_step"]) for record in official] != expected_steps:
        raise ValueError("Official golden metrics are not contiguous")
    if [int(record["update_step"]) for record in enactive] != expected_steps:
        raise ValueError("Enactive golden metrics are not contiguous")
    if [int(record["state_step"]) for record in official] != expected_steps:
        raise ValueError("Official optimizer state steps are not contiguous")
    scalar_values = [
        float(record[name])
        for records, names in (
            (official, ("loss", "grad_norm", "param_norm")),
            (enactive, ("loss", "grad_norm", "learning_rate")),
        )
        for record in records
        for name in names
    ]
    if not np.all(np.isfinite(np.asarray(scalar_values, dtype=np.float64))):
        raise ValueError("OpenPI CI golden contains non-finite scalar metrics")
    comparison = manifest["comparison"]
    if not comparison.get("passed") or not comparison.get("cross_framework_passed"):
        raise ValueError("Stored OpenPI comparison did not pass")
    if not comparison["cross_framework_series"].get("passed"):
        raise ValueError("Stored OpenPI scalar trajectory did not pass")
    if not all(item.get("cross_framework_passed") for item in comparison["milestone_reports"]):
        raise ValueError("Stored OpenPI milestone comparison did not pass")

    fixture_steps = manifest["official_fixture_contracts"]["steps"]
    for record, fixture in zip(official, fixture_steps, strict=True):
        fixture_hashes = {
            name: fixture["arrays"][name]["sha256"]
            for name in FIXTURE_FIELDS
        }
        if record["fixture_sha256"] != fixture_hashes:
            raise ValueError(f"Official metric/fixture hash mismatch at step {record['update_step']}")

    official_loss = np.asarray([float(record["loss"]) for record in official], dtype=np.float64)
    enactive_loss = np.asarray([float(record["loss"]) for record in enactive], dtype=np.float64)
    official_grad = np.asarray([float(record["grad_norm"]) for record in official], dtype=np.float64)
    enactive_grad = np.asarray([float(record["grad_norm"]) for record in enactive], dtype=np.float64)
    loss_relative = np.abs(enactive_loss - official_loss) / np.maximum(
        np.abs(official_loss), np.finfo(np.float64).tiny
    )
    grad_relative = np.abs(enactive_grad - official_grad) / np.maximum(
        np.abs(official_grad), np.finfo(np.float64).tiny
    )
    cross = comparison["cross_framework_series"]
    limits = cross["limits"]
    computed_checks = {
        "loss_max_relative": float(np.max(loss_relative)) <= float(limits["loss_max_relative"]),
        "loss_final_relative": float(loss_relative[-1]) <= float(limits["loss_final_relative"]),
        "grad_median_relative": float(np.median(grad_relative))
        <= float(limits["grad_median_relative"]),
        "grad_p95_relative": float(np.quantile(grad_relative, 0.95))
        <= float(limits["grad_p95_relative"]),
        "grad_max_relative": float(np.max(grad_relative)) <= float(limits["grad_max_relative"]),
        "grad_final_relative": float(grad_relative[-1]) <= float(limits["grad_final_relative"]),
        "grad_outlier_fraction": float(
            np.mean(grad_relative > float(cross["grad_outlier_relative_threshold"]))
        )
        <= float(limits["grad_outlier_fraction"]),
    }
    if not all(computed_checks.values()) or computed_checks != cross["checks"]:
        raise ValueError(f"Stored scalar trajectory fails current golden limits: {computed_checks}")

    for record in enactive:
        step = int(record["update_step"])
        expected_lr = peak_learning_rate * step / (warmup_steps + 1)
        if not math.isclose(float(record["learning_rate"]), expected_lr, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"Golden learning rate diverges from the recipe scheduler at step {step}")


def _validate_recipe_binding(manifest: dict[str, Any], *, repo: Path) -> tuple[float, int]:
    """Validate the checkout binding and return the schedule for the recorded metrics."""
    configs = manifest.get("configs")
    source = manifest["source"]
    historical = "configuration_ownership_migration" in manifest
    if source.get("enactive_git_head") == _RECORDED_ENACTIVE_REVISION and not historical:
        raise ValueError("OpenPI CI golden historical recipe requires configuration ownership migration metadata")
    if historical:
        if (
            source.get("enactive_git_head") != _RECORDED_ENACTIVE_REVISION
            or source.get("enactive_revision_basis") != "launch_provenance"
            or configs != _RECORDED_CONFIGS
        ):
            raise ValueError("OpenPI CI golden historical recipe provenance changed")
        migration = manifest["configuration_ownership_migration"]
        configs = migration.get("current_configs") if isinstance(migration, dict) else None

    if not isinstance(configs, dict) or set(configs) != set(CONFIG_PATHS):
        raise ValueError("OpenPI CI golden current config set changed")
    for relative, expected_sha256 in configs.items():
        if sha256_file(repo / relative) != expected_sha256:
            raise ValueError(f"OpenPI CI config changed without updating the golden recipe binding: {relative}")

    if historical:
        return 5e-5, 10_000
    runtime = yaml.safe_load((repo / RUNTIME_CONFIG_PATH).read_text(encoding="utf-8"))["training"]
    return float(runtime["learning_rate"]), int(runtime["warmup_steps"])


def validate_golden(
    *,
    repo: Path,
    golden_dir: Path,
) -> dict[str, Any]:
    manifest = _json_object(golden_dir / "manifest.json")
    if manifest.get("contract") != GOLDEN_CONTRACT:
        raise ValueError(f"Unsupported OpenPI CI golden contract: {manifest.get('contract')!r}")
    if manifest.get("profile") != PROFILE_NAME:
        raise ValueError(f"OpenPI CI golden requires profile {PROFILE_NAME!r}, got {manifest.get('profile')!r}")
    settings = sdpa_model_settings(repo)
    legacy_attention = manifest.get("mot_attention_implementation")
    if "mot_attention_implementation" in manifest and legacy_attention != PROFILE_NAME:
        raise ValueError("OpenPI CI golden legacy MoT attention must be SDPA")
    if "operator_value_naming_migration" in manifest:
        original = manifest["operator_value_naming_migration"]["original_identity"]
        if original.get("profile") != PROFILE_NAME or original.get("mot_attention_implementation") != PROFILE_NAME:
            raise ValueError("OpenPI CI golden original identity must record SDPA")
    if "operators" in manifest:
        if manifest["operators"] != settings.operators:
            raise ValueError("OpenPI CI golden operators changed")
        execution = manifest.get("training_attention_execution")
    elif legacy_attention == PROFILE_NAME:
        execution = normalize_training_attention_execution(manifest.get("training_attention_execution"))
    else:
        raise ValueError("OpenPI CI golden requires explicit SDPA operator evidence")
    if execution != settings.training_attention_execution:
        raise ValueError("Stored training attention does not match the golden profile")
    num_steps = int(manifest.get("num_steps", -1))
    if num_steps < MINIMUM_STEPS:
        raise ValueError(f"OpenPI CI golden must contain at least {MINIMUM_STEPS} steps")
    if int(manifest.get("global_batch_size", -1)) != 256:
        raise ValueError("OpenPI CI golden must use global batch size 256")
    required_milestones = {1, 10, num_steps}
    milestones = {int(value) for value in manifest.get("milestones", ())}
    if not required_milestones.issubset(milestones):
        raise ValueError(f"OpenPI CI golden milestones must include {sorted(required_milestones)}")
    source = manifest["source"]
    if source.get("openpi_git_head") != OFFICIAL_OPENPI_REVISION:
        raise ValueError("OpenPI CI golden source revision changed")
    if source.get("openpi_train_py_sha256") != OFFICIAL_TRAIN_PY_SHA256:
        raise ValueError("OpenPI CI golden train.py hash changed")
    if _HEX_40.fullmatch(str(source.get("enactive_git_head"))) is None:
        raise ValueError("OpenPI CI golden Enactive revision is invalid")
    peak_learning_rate, warmup_steps = _validate_recipe_binding(manifest, repo=repo)

    tensor_metadata = manifest["tensor_archive"]
    tensor_path = golden_dir / str(tensor_metadata["filename"])
    if sha256_file(tensor_path) != tensor_metadata["sha256"]:
        raise ValueError("OpenPI CI compact tensor archive hash mismatch")
    with np.load(tensor_path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(tensor_metadata["keys"]):
            raise ValueError("OpenPI CI compact tensor archive keys changed")
        expected_keys = {
            f"step_{step:06d}__{name}__{suffix}"
            for step in range(1, num_steps + 1)
            for name in FIXTURE_FIELDS
            for suffix in ("indices", "values")
        }
        expected_keys.update(
            key
            for item in manifest["milestone_tensors"]
            for key in (item["index_key"], item["value_key"])
        )
        if set(archive.files) != expected_keys:
            raise ValueError("OpenPI CI compact tensor archive contains unexpected evidence")
        _validate_fixture_contracts(manifest, archive)
        _validate_milestone_samples(manifest, archive)
    _validate_metric_trajectory(
        manifest, peak_learning_rate=peak_learning_rate, warmup_steps=warmup_steps,
    )
    return manifest


def _resolve_repo_path(repo: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return Path(os.path.abspath(repo / path if not path.is_absolute() else path))


def _resolve_policy_tokenizer(
    repo: Path,
    *,
    policy_tokenizer: str | None,
    openpi_data_home: Path | None,
) -> Path:
    candidates: list[Path] = []
    if policy_tokenizer:
        candidates.append(_resolve_repo_path(repo, policy_tokenizer))
    if openpi_data_home is not None:
        candidates.append(openpi_data_home / "big_vision" / "paligemma_tokenizer.model")
    if os.environ.get("OPENPI_DATA_HOME"):
        candidates.append(Path(os.environ["OPENPI_DATA_HOME"]).expanduser() / "big_vision" / "paligemma_tokenizer.model")
    candidates.append(repo / "datasets" / "openpi" / "paligemma_tokenizer.model")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"PaliGemma tokenizer.model not found (searched: {searched})")


def _prepare_profile_checkpoint(
    *,
    base_checkpoint: Path,
    profile_checkpoint: Path,
    settings: GoldenModelSettings,
) -> Path:
    """Create a profile checkpoint with shared weights and the selected execution settings."""
    if profile_checkpoint.resolve() == base_checkpoint.resolve():
        raise ValueError("Profile checkpoint must be separate from the base checkpoint")
    config_path = base_checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Base Enactive checkpoint is missing config.json: {config_path}")
    profile_checkpoint.mkdir(parents=True, exist_ok=True)
    for entry in base_checkpoint.iterdir():
        if entry.name == "config.json":
            continue
        target = profile_checkpoint / entry.name
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        source = entry.resolve()
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected JSON object in {config_path}")
    config["operators"] = settings.operators
    config["training_attention_execution"] = settings.training_attention_execution
    generator = (config.get("dit_config") or {}).get("generator_cfg")
    if generator is not None:
        generator.pop("operators", None)
        generator.pop("training_attention_execution", None)
    atomic_json(profile_checkpoint / "config.json", config)
    return profile_checkpoint


def _prepare_base_enactive_checkpoint(
    *,
    repo: Path,
    workspace: Path,
    openpi_root: Path,
    openpi_python: Path,
    enactive_python: Path,
    jax_checkpoint: Path,
    assets_dir: Path,
    policy_tokenizer: Path,
) -> Path:
    """Convert official JAX pi0.5 weights into an fp32 Enactive base checkpoint."""
    prep_dir = workspace / "prepared_checkpoints"
    fp32_pytorch_dir = prep_dir / "openpi_fp32_pytorch"
    enactive_base_dir = prep_dir / "enactive_base"
    if not (fp32_pytorch_dir / "model.safetensors").is_file():
        fp32_pytorch_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(repo), str(openpi_root / "src")))
        subprocess.run(
            [
                str(openpi_python),
                str(repo / "tools" / "openpi" / "convert_official_jax_pi05_fp32.py"),
                "--openpi-root",
                str(openpi_root),
                "--checkpoint-dir",
                str(jax_checkpoint),
                "--output-path",
                str(fp32_pytorch_dir),
            ],
            cwd=repo,
            env=env,
            check=True,
        )
    if not (enactive_base_dir / "config.json").is_file():
        norm_json = assets_dir / "physical-intelligence" / "libero" / "norm_stats.json"
        if not norm_json.is_file():
            raise FileNotFoundError(f"Missing OpenPI normalization stats: {norm_json}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo)
        subprocess.run(
            [
                str(enactive_python),
                str(repo / "tools" / "openpi" / "convert_openpi_pi05_to_policy.py"),
                "--openpi-checkpoint",
                str(fp32_pytorch_dir),
                "--output-dir",
                str(enactive_base_dir),
                "--dtype",
                "float32",
                "--action-horizon",
                "10",
                "--no-discrete-state-input",
                "--normalization-json",
                str(norm_json),
                "--policy-tokenizer",
                str(policy_tokenizer),
            ],
            cwd=repo,
            env=env,
            check=True,
        )
    return enactive_base_dir


def verify_gpu(
    *,
    repo: Path,
    workspace: Path,
    openpi_root: Path,
    openpi_python: Path,
    enactive_python: Path,
    jax_checkpoint: Path,
    assets_dir: Path | None = None,
    enactive_checkpoint: Path | None = None,
    policy_tokenizer: str | None = None,
    lerobot_home: Path | None = None,
    openpi_data_home: Path | None = None,
    num_steps: int = MINIMUM_STEPS,
    global_batch_size: int = 256,
    image_batch_size: int = 64,
    milestones: tuple[int, ...] = (1, 10, 20),
    official_gpus: str = "0,1,2,3",
    enactive_gpus: str = "4,5,6,7",
    execution_mode: str = "sequential",
    export_golden_after: bool = False,
    replay_baseline: Path | None = None,
    keep_fixtures: bool = False,
) -> dict[str, Any]:
    """Train Enactive against live or saved official JAX OpenPI results."""
    if replay_baseline is not None:
        if enactive_checkpoint is not None or export_golden_after or keep_fixtures:
            raise ValueError("Replay uses the baseline checkpoint and does not export or capture a golden")
        if workspace.exists() and any(workspace.iterdir()):
            raise FileExistsError(f"Replay workspace must be new or empty: {workspace}")
        official = _json_object(replay_baseline / "lockstep" / "official" / "complete.json")
        if official.get("train_py_sha256") != OFFICIAL_TRAIN_PY_SHA256:
            raise ValueError("Replay uses the pinned official OpenPI train.py hash")
        enactive_checkpoint = replay_baseline / "init_checkpoint"
    workspace.mkdir(parents=True, exist_ok=True)
    resolved_assets_dir = assets_dir if assets_dir is not None else jax_checkpoint / "assets"
    if enactive_checkpoint is not None:
        base_enactive_checkpoint = enactive_checkpoint
    else:
        tokenizer_path = _resolve_policy_tokenizer(
            repo,
            policy_tokenizer=policy_tokenizer,
            openpi_data_home=openpi_data_home,
        )
        base_enactive_checkpoint = _prepare_base_enactive_checkpoint(
            repo=repo,
            workspace=workspace,
            openpi_root=openpi_root,
            openpi_python=openpi_python,
            enactive_python=enactive_python,
            jax_checkpoint=jax_checkpoint,
            assets_dir=resolved_assets_dir,
            policy_tokenizer=tokenizer_path,
        )

    runtime_config = repo / "scripts/configs/runtime/vla__openpi_pi05_libero.yaml"
    accelerate_config = (
        repo / "scripts/configs/runtime/accelerate/fsdp_full_shard_g4_limit_all_gathers.yaml"
    )
    settings = sdpa_model_settings(repo)
    profile_dir = workspace / PROFILE_NAME
    checkpoint = _prepare_profile_checkpoint(
        base_checkpoint=base_enactive_checkpoint,
        profile_checkpoint=profile_dir / "init_checkpoint",
        settings=settings,
    )
    lockstep_workspace = profile_dir / "lockstep"
    command = [
        str(enactive_python),
        str(repo / "tools" / "openpi" / "run_openpi_pi05_lockstep.py"),
        "--enactive-python", str(enactive_python),
        "--enactive-checkpoint", str(checkpoint),
        "--runtime-config", str(runtime_config),
        "--accelerate-config", str(accelerate_config),
        "--workspace", str(lockstep_workspace),
        "--num-steps", str(num_steps),
        "--global-batch-size", str(global_batch_size),
        "--image-batch-size", str(image_batch_size),
        "--milestones", *map(str, milestones),
        "--enactive-gpus", enactive_gpus,
        "--execution-mode", execution_mode,
        "--expected-operators", json.dumps(settings.operators, sort_keys=True, separators=(",", ":")),
    ]
    if replay_baseline is not None:
        command.extend(["--replay-reference", str(replay_baseline / "lockstep")])
    else:
        command.extend([
            "--openpi-root", str(openpi_root),
            "--openpi-python", str(openpi_python),
            "--base-params", str(jax_checkpoint / "params"),
            "--assets-dir", str(resolved_assets_dir),
            "--official-gpus", official_gpus,
        ])
        if lerobot_home is not None:
            command.extend(["--lerobot-home", str(lerobot_home)])
        if openpi_data_home is not None:
            command.extend(["--openpi-data-home", str(openpi_data_home)])
        if keep_fixtures:
            command.append("--keep-fixtures")

    proc = subprocess.run(command, cwd=repo, check=False)
    comparison_path = lockstep_workspace / "comparison.json"
    comparison = _json_object(comparison_path) if comparison_path.is_file() else {}
    worker_record = lockstep_workspace / "enactive" / "complete.json"
    complete = _json_object(worker_record) if worker_record.is_file() else {}
    passed = (
        proc.returncode == 0
        and comparison.get("cross_framework_passed") is True
        and complete.get("operators") == settings.operators
        and complete.get("training_attention_execution") == settings.training_attention_execution
    )
    series = comparison.get("cross_framework_series", {})
    result = {
        "passed": passed,
        "returncode": proc.returncode,
        "lockstep_workspace": str(lockstep_workspace),
        "comparison_json": str(comparison_path),
        "operators": complete.get("operators"),
        "expected_operators": settings.operators,
        "training_attention_execution": complete.get("training_attention_execution"),
        "expected_training_attention_execution": settings.training_attention_execution,
        "loss_relative": series.get("loss_relative"),
        "grad_norm_relative": series.get("grad_norm_relative"),
        "exported_golden": None,
    }
    if passed and export_golden_after:
        exported = export_golden(
            repo=repo, workspace=lockstep_workspace, output_dir=repo / GOLDEN_DIR, replace=True,
        )
        result["exported_golden"] = str(exported)

    summary = {
        "contract": "enactive.openpi.pi05.ci-gpu-verify.v1",
        "passed": passed,
        "num_steps": int(num_steps),
        "global_batch_size": int(global_batch_size),
        "milestones": [int(m) for m in milestones],
        "execution_mode": "replay" if replay_baseline is not None else execution_mode,
        "replay_baseline": str(replay_baseline) if replay_baseline is not None else None,
        "profiles": {PROFILE_NAME: result},
    }
    atomic_json(workspace / "summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export", help="Export a passed GPU lockstep workspace")
    export.add_argument("--workspace", required=True)
    export.add_argument("--output-dir", default=GOLDEN_DIR)
    export.add_argument("--replace", action="store_true")
    export.add_argument("--enactive-source-revision")
    check = subparsers.add_parser("check", help="Validate the checked-in golden without OpenPI")
    check.add_argument("--golden-dir", default=GOLDEN_DIR)
    verify = subparsers.add_parser(
        "verify-gpu",
        help="Train Enactive on GPU and compare with live or saved official OpenPI results",
    )
    verify.add_argument("--workspace", required=True)
    for command in (export, check, verify):
        command.add_argument("--profile", choices=(PROFILE_NAME,), default=PROFILE_NAME)
    verify.add_argument("--openpi-root", default=os.environ.get("OPENPI_ROOT", "../reference/openpi"))
    verify.add_argument("--openpi-python")
    verify.add_argument("--enactive-python", default=sys.executable)
    verify.add_argument("--jax-checkpoint", default="outputs/openpi/pi05_base")
    verify.add_argument("--assets-dir", help="OpenPI assets directory containing physical-intelligence/libero/norm_stats.json (defaults to <jax-checkpoint>/assets).")
    verify.add_argument("--enactive-checkpoint")
    verify.add_argument("--policy-tokenizer")
    verify.add_argument("--lerobot-home")
    verify.add_argument("--openpi-data-home")
    verify.add_argument("--num-steps", type=int, default=MINIMUM_STEPS)
    verify.add_argument("--global-batch-size", type=int, default=256)
    verify.add_argument("--image-batch-size", type=int, default=64)
    verify.add_argument("--milestones", type=int, nargs="+", default=(1, 10, 20))
    verify.add_argument("--official-gpus", default="0,1,2,3")
    verify.add_argument("--enactive-gpus", default="4,5,6,7")
    verify.add_argument("--execution-mode", choices=("sequential", "concurrent"), default="sequential")
    reference = verify.add_mutually_exclusive_group()
    reference.add_argument(
        "--replay-baseline",
        help="Saved profile directory containing init_checkpoint and lockstep/{official,exchange}.",
    )
    reference.add_argument(
        "--keep-fixtures",
        action="store_true",
        help="Keep complete batches from a sequential live run for future replay.",
    )
    verify.add_argument(
        "--export-golden",
        action="store_true",
        help="Refresh the checked-in SDPA golden after live GPU parity passes.",
    )
    args = parser.parse_args()
    if args.command == "verify-gpu":
        if (args.keep_fixtures or args.replay_baseline) and args.execution_mode != "sequential":
            verify.error("Replay and fixture retention both require sequential execution")
        if args.replay_baseline and (args.enactive_checkpoint or args.export_golden):
            verify.error("--replay-baseline cannot be combined with --enactive-checkpoint or --export-golden")
    return args


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[2]
    if args.command == "export":
        path = export_golden(
            repo=repo,
            workspace=(repo / args.workspace).resolve(),
            output_dir=(repo / args.output_dir).resolve(),
            replace=args.replace,
            enactive_source_revision=args.enactive_source_revision,
        )
        print(f"openpi_ci_golden={path}")
        return 0
    if args.command == "verify-gpu":
        openpi_root = _resolve_repo_path(repo, args.openpi_root)
        openpi_python = (
            _resolve_repo_path(repo, args.openpi_python)
            if args.openpi_python
            else openpi_root / ".venv" / "bin" / "python"
        )
        enactive_python = _resolve_repo_path(repo, args.enactive_python)
        summary = verify_gpu(
            repo=repo,
            workspace=_resolve_repo_path(repo, args.workspace),
            openpi_root=openpi_root,
            openpi_python=openpi_python,
            enactive_python=enactive_python,
            jax_checkpoint=_resolve_repo_path(repo, args.jax_checkpoint),
            assets_dir=_resolve_repo_path(repo, args.assets_dir) if args.assets_dir else None,
            enactive_checkpoint=(
                _resolve_repo_path(repo, args.enactive_checkpoint)
                if args.enactive_checkpoint
                else None
            ),
            policy_tokenizer=args.policy_tokenizer,
            lerobot_home=_resolve_repo_path(repo, args.lerobot_home) if args.lerobot_home else None,
            openpi_data_home=(
                _resolve_repo_path(repo, args.openpi_data_home) if args.openpi_data_home else None
            ),
            num_steps=args.num_steps,
            global_batch_size=args.global_batch_size,
            image_batch_size=args.image_batch_size,
            milestones=tuple(args.milestones),
            official_gpus=args.official_gpus,
            enactive_gpus=args.enactive_gpus,
            execution_mode=args.execution_mode,
            export_golden_after=args.export_golden,
            replay_baseline=_resolve_repo_path(repo, args.replay_baseline) if args.replay_baseline else None,
            keep_fixtures=args.keep_fixtures,
        )
        item = summary["profiles"][PROFILE_NAME]
        loss_rel = item.get("loss_relative") or {}
        grad_rel = item.get("grad_norm_relative") or {}
        print(
            f"openpi_gpu_verify profile={PROFILE_NAME} passed={item['passed']} "
            f"loss_max_rel={loss_rel.get('max')} grad_median_rel={grad_rel.get('median')} "
            f"comparison={item['comparison_json']}"
        )
        return 0 if summary["passed"] else 1
    manifest = validate_golden(repo=repo, golden_dir=(repo / args.golden_dir).resolve())
    recipe = "historical" if "configuration_ownership_migration" in manifest else "current"
    print(
        "openpi_ci_golden_ok "
        f"profile={manifest['profile']} steps={manifest['num_steps']} "
        f"batch={manifest['global_batch_size']} source={manifest['source']['openpi_git_head']} "
        f"recipe={recipe}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
