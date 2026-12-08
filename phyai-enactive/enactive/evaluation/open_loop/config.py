"""Env-derived configuration for the open-loop eval entrypoint.

``scripts/entrypoints/eval/eval_trained_data.py`` is driven entirely by
``EVAL_*`` environment variables (set by ``enactive eval data`` in
``cli/commands/eval.py``). The launcher resolves these values for an actual
run and passes the selected settings to each batch worker. Inference steps
use the shared checkpoint resolver unless the evaluation requests an override.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch

from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths
from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_valid_action_dim
from enactive.runtime.inference.common.checkpoint import resolve_num_inference_steps


@dataclass(frozen=True)
class OpenLoopEvalConfig:
    """Environment-derived settings for a single open-loop invocation."""

    # ---- paths / dataset selection ----
    repo_root: str
    model_path: str
    metadata_path: str
    metadata_config_path: str
    dataset_backend: str
    dataset_path: str
    data_config: str
    eval_output_base: str
    batch_output_prefix: str
    output_is_exact: bool
    prompt_path: str
    prompt_source: str
    inference_runtime: str | None
    # ---- inference settings ----
    num_test_samples: int
    num_inference_steps: int
    action_dim: int
    num_workers: int
    sample_indices: tuple[int, ...] | None
    device: str
    context_mix_override: str | None
    summary_generation: bool
    # ---- Pi temporal-ensemble settings ----
    pi_num_samples: int
    pi_smooth_sigma: float
    pi_chunk_ensemble: int
    pi_act_lambda: float
    pi_init_mode: str | None
    action_chunking: str
    rtc_strategy: str
    rtc_max_prefix_steps: int | None
    action_execute_horizon: int | None
    seed: int
    normalization_path: str | None = None
    normalization_task: str | None = None

    @classmethod
    def from_env(cls, repo_root: Path) -> "OpenLoopEvalConfig":
        model_path = os.environ.get("EVAL_MODEL_PATH", str(repo_root / "output/policy-init-pi"))

        explicit_output_dir = os.environ.get("EVAL_OUTPUT_DIR", "").strip()
        eval_output_base = explicit_output_dir or str(repo_root / "outputs/eval")
        model_path_exists = Path(model_path).expanduser().exists()
        prompt_path, prompt_source = "", "unresolved"
        if model_path_exists or os.environ.get("EVAL_PROMPT_PATH", "").strip():
            prompt_path, prompt_source = resolve_prompt_path(
                model_path,
                env_var="EVAL_PROMPT_PATH",
                repo_root=repo_root,
                require_checkpoint=model_path_exists,
            )

        sample_indices_raw = os.environ.get("EVAL_SAMPLE_INDICES", "").strip()
        sample_indices = (
            tuple(int(x.strip()) for x in sample_indices_raw.split(",") if x.strip())
            if sample_indices_raw
            else None
        )
        context_mix_env = os.environ.get("EVAL_CONTEXT_MIX", None)

        return cls(
            repo_root=str(repo_root.resolve()),
            model_path=model_path,
            metadata_path=os.environ.get("EVAL_METADATA_PATH", "").strip(),
            metadata_config_path=os.environ.get("EVAL_METADATA_CONFIG_PATH", "").strip(),
            dataset_backend=os.environ.get("EVAL_DATASET_BACKEND", "auto"),
            dataset_path=os.environ.get("EVAL_DATASET_PATH", "").strip(),
            data_config=os.environ.get("EVAL_DATA_CONFIG", "").strip(),
            eval_output_base=eval_output_base,
            batch_output_prefix=os.environ.get("EVAL_BATCH_OUTPUT_PREFIX", "").strip(),
            output_is_exact=bool(explicit_output_dir),
            prompt_path=prompt_path,
            prompt_source=prompt_source,
            inference_runtime=os.environ.get("EVAL_INFERENCE_RUNTIME") or None,
            num_test_samples=int(os.environ.get("EVAL_NUM_SAMPLES", "50")),
            num_inference_steps=resolve_num_inference_steps(model_path, env_var="EVAL_NUM_INFERENCE_STEPS"),
            action_dim=resolve_valid_action_dim(model_path) if model_path_exists else 4,
            num_workers=int(os.environ.get("EVAL_NUM_WORKERS", "0")),
            sample_indices=sample_indices,
            device=os.environ.get("EVAL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
            context_mix_override=context_mix_env if context_mix_env else None,
            summary_generation=os.environ.get("EVAL_SUMMARY_GENERATION", "1").strip().lower()
            not in {"0", "false", "no", "off"},
            pi_num_samples=int(os.environ.get("EVAL_PI_NUM_SAMPLES", "1")),
            pi_smooth_sigma=float(os.environ.get("EVAL_PI_SMOOTH_SIGMA", "0.0")),
            pi_chunk_ensemble=int(os.environ.get("EVAL_PI_CHUNK_ENSEMBLE", "1")),
            pi_act_lambda=float(os.environ.get("EVAL_PI_ACT_LAMBDA", "0.1")),
            pi_init_mode=(os.environ.get("EVAL_PI_INIT_MODE") or "").strip().lower() or None,
            action_chunking=os.environ.get("EVAL_ACTION_CHUNKING", "auto"),
            rtc_strategy=os.environ.get("EVAL_RTC_STRATEGY", "auto"),
            rtc_max_prefix_steps=(
                int(os.environ["EVAL_RTC_MAX_PREFIX_STEPS"])
                if os.environ.get("EVAL_RTC_MAX_PREFIX_STEPS")
                else None
            ),
            action_execute_horizon=(
                int(os.environ["EVAL_ACTION_EXECUTE_HORIZON"])
                if os.environ.get("EVAL_ACTION_EXECUTE_HORIZON")
                else None
            ),
            seed=int(os.environ.get("EVAL_SEED", "42")),
            normalization_path=os.environ.get("EVAL_NORMALIZATION_PATH") or None,
            normalization_task=os.environ.get("EVAL_NORMALIZATION_TASK") or None,
        )

    def resolve_metadata_paths(self) -> tuple[str, str]:
        metadata_path = self.metadata_path or find_checkpoint_metadata_paths(self.model_path)[0]
        if not metadata_path or not self.metadata_config_path:
            raise FileNotFoundError(
                "Eval metadata/config not found. Set EVAL_METADATA_CONFIG_PATH to an evaluation "
                "dataset config. Set EVAL_METADATA_PATH to override checkpoint-local vla_metadata.json.\n"
                f"  model_path={self.model_path}\n"
                f"  metadata_path={metadata_path}\n"
                f"  eval_config_override={self.metadata_config_path or None}"
            )
        return metadata_path, self.metadata_config_path

    def batch_output_directory(self, metadata_config_path: str) -> Path:
        if self.output_is_exact:
            return Path(self.eval_output_base)
        if self.batch_output_prefix:
            return Path(f"{self.batch_output_prefix}_batch")

        identity = (
            Path(self.model_path).expanduser().resolve(),
            Path(metadata_config_path).expanduser().resolve(),
            Path(self.dataset_path).expanduser().resolve() if self.dataset_path else "",
            self.data_config,
            self.dataset_backend,
        )
        fingerprint = sha256(b"\0".join(os.fsencode(component) for component in identity)).hexdigest()[:16]
        return Path(self.eval_output_base) / f"eval_trained_data_{fingerprint}_batch"

    def validate_navigation_options(self) -> None:
        requested_joint_options = {
            "--inference-runtime": self.inference_runtime is not None,
            "--action-chunking": self.action_chunking not in ("auto", "sync"),
            "--rtc-strategy": self.rtc_strategy != "auto",
            "--rtc-max-prefix-steps": self.rtc_max_prefix_steps is not None,
            "--action-execute-horizon": self.action_execute_horizon is not None,
        }
        unsupported = [name for name, requested in requested_joint_options.items() if requested]
        if unsupported:
            raise ValueError(f"A joint-position checkpoint is required for {', '.join(unsupported)}")


def select_eval_sample_indices(
    *,
    total_len: int,
    num_samples: int,
    seed: int,
    sample_indices: tuple[int, ...] | None,
    streaming_dataset: bool,
) -> list[int]:
    """Resolve open-loop samples without silently changing user intent."""

    if total_len < 0:
        raise ValueError(f"Dataset length must be non-negative, got {total_len}")
    if sample_indices:
        if streaming_dataset:
            raise ValueError(
                "--sample-indices is not supported for streaming datasets; "
                "use --samples to evaluate a deterministic prefix"
            )
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("--sample-indices must not contain duplicates")
        invalid = [index for index in sample_indices if not 0 <= index < total_len]
        if invalid:
            raise ValueError(
                f"--sample-indices contains out-of-range values {invalid} "
                f"for dataset length {total_len}"
            )
        return list(sample_indices)
    if num_samples < 0:
        raise ValueError(f"--samples must be non-negative, got {num_samples}")
    selected_count = min(num_samples, total_len)
    if streaming_dataset:
        return list(range(selected_count))
    return random.Random(seed).sample(range(total_len), selected_count)


__all__ = ["OpenLoopEvalConfig", "select_eval_sample_indices"]
