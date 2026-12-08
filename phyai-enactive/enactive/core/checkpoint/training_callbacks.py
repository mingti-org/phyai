"""Trainer callbacks that own checkpoint publication and consistency gates."""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback

from enactive.core.checkpoint.publication import raise_checkpoint_publication_error, write_checkpoint_json
from enactive.core.checkpoint.sidecars import save_checkpoint_prompt, save_vla_checkpoint_metadata
from enactive.core.checkpoint.schema import (
    CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
    CHECKPOINT_CONSISTENCY_MARKER_VERSION,
    assert_brand_neutral_checkpoint_payload,
    ensure_deepspeed_latest_record,
    finalize_policy_checkpoint,
    validate_policy_checkpoint_node_local_save_candidate,
    validate_policy_checkpoint_sync_candidate,
)
from enactive.core.common.json_utils import atomic_write_path

logger = logging.getLogger(__name__)


_DCP_STATE_DIRECTORY_NAMES = ("pytorch_model_fsdp_0", "optimizer_0")


def make_dcp_metadata_portable(checkpoint_dir: str | Path) -> tuple[str, ...]:
    """Remove the writer-local checkpoint path from completed DCP metadata.

    PyTorch DCP stores the absolute save directory in
    ``storage_meta.checkpoint_id`` even though ``FileSystemReader`` loads from
    the caller-provided directory and checkpoint-local shard paths. Clearing
    that provenance keeps resumable checkpoints relocatable and prevents host
    paths from leaking into published artifacts.
    """

    root = Path(checkpoint_dir)
    rewritten: list[str] = []
    for directory_name in _DCP_STATE_DIRECTORY_NAMES:
        metadata_path = root / directory_name / ".metadata"
        if not metadata_path.is_file():
            continue
        try:
            with metadata_path.open("rb") as stream:
                metadata = pickle.load(stream)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ImportError) as exc:
            raise ValueError(f"Cannot load DCP metadata for portability rewrite: {metadata_path}") from exc

        storage_meta = getattr(metadata, "storage_meta", None)
        if storage_meta is None or not hasattr(storage_meta, "checkpoint_id"):
            raise ValueError(
                "DCP metadata is missing storage_meta.checkpoint_id: "
                f"{metadata_path}"
            )
        if storage_meta.checkpoint_id is None:
            continue
        storage_meta.checkpoint_id = None

        try:
            with atomic_write_path(metadata_path) as temporary:
                with temporary.open("wb") as stream:
                    pickle.dump(metadata, stream, protocol=pickle.HIGHEST_PROTOCOL)
                    stream.flush()
                    os.fsync(stream.fileno())
        except OSError as exc:
            raise ValueError(f"Cannot publish portable DCP metadata: {metadata_path}") from exc
        rewritten.append(metadata_path.relative_to(root).as_posix())
    return tuple(rewritten)


def should_write_checkpoint_artifacts(args: Any, state: Any) -> bool:
    """Match Trainer's node-local checkpoint ownership decision."""

    should_save = getattr(args, "should_save", None)
    if should_save is not None:
        return bool(should_save)
    return bool(getattr(state, "is_world_process_zero", True))


def _distributed_world_size() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_world_size())
    return 1


def _node_local_world_size() -> int | None:
    for key in ("LOCAL_WORLD_SIZE", "NUM_GPUS_PER_NODE"):
        raw = os.environ.get(key)
        if raw is None:
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if value > 0:
            return value
    return None


def _dcp_understander_vocab_size(checkpoint_dir: Path) -> int | None:
    dcp_dir = checkpoint_dir / "pytorch_model_fsdp_0"
    if not (dcp_dir / ".metadata").is_file():
        return None
    from torch.distributed.checkpoint import FileSystemReader

    try:
        metadata = FileSystemReader(str(dcp_dir)).read_metadata().state_dict_metadata
    except (
        OSError,
        RuntimeError,
        ValueError,
        pickle.PickleError,
        EOFError,
        AttributeError,
        ImportError,
    ) as exc:
        raise ValueError(f"Cannot read FSDP checkpoint metadata: {dcp_dir}") from exc
    candidates: set[int] = set()
    for key, value in metadata.items():
        name = str(key)
        if not (
            (name.startswith("understander.") or ".understander." in name)
            and name.endswith("embed_tokens.weight")
        ):
            continue
        shape = tuple(int(dim) for dim in getattr(value, "size", ()))
        if len(shape) == 2 and shape[0] > 0 and shape[1] > 0:
            candidates.add(shape[0])
    if len(candidates) > 1:
        raise ValueError(
            "FSDP checkpoint contains understander embedding tables with different "
            f"vocabulary sizes: {sorted(candidates)}"
        )
    return next(iter(candidates), None)


def ensure_checkpoint_config(checkpoint_dir: str | Path, model: Any) -> None:
    """Publish config.json when a distributed writer emitted only state shards."""

    root = Path(checkpoint_dir)
    config_path = root / "config.json"
    dcp_vocab_size = _dcp_understander_vocab_size(root)
    current = model
    seen: set[int] = set()
    config = None
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        config = getattr(current, "config", None)
        if config is not None:
            break
        current = getattr(current, "module", None)
    prompt_name = save_checkpoint_prompt(root, config) if config is not None else None
    existing = config_path.is_file()
    if existing and dcp_vocab_size is None and prompt_name is None:
        return
    if config is None and not existing:
        raise RuntimeError(
            "Distributed checkpoint did not contain config.json and model.config "
            "could not be resolved"
        )

    if existing:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    elif hasattr(config, "to_dict"):
        payload = config.to_dict()
    else:
        payload = None
    if payload is not None:
        if not isinstance(payload, dict):
            raise TypeError("model.config.to_dict() must return a JSON object")
        if existing and dcp_vocab_size is None:
            if payload.get("prompt_path") == prompt_name:
                return
        else:
            from enactive.modeling.models.common.enactive_base_save import (
                checkpoint_config_payload_for_save,
            )

            payload = checkpoint_config_payload_for_save(
                current,
                payload,
                understander_vocab_size=dcp_vocab_size,
            )
        if prompt_name is not None:
            payload["prompt_path"] = prompt_name
        assert_brand_neutral_checkpoint_payload(payload, artifact_name="config.json")
        write_checkpoint_json(config_path, payload, default=str)
        return

    if hasattr(config, "save_pretrained"):
        config.save_pretrained(root)
        if config_path.is_file():
            return
    raise RuntimeError("model.config cannot publish checkpoint-local config.json")


class CheckpointSaveCallback(TrainerCallback):
    """Run an artifact-specific save hook and propagate failures to every rank."""

    def on_save(self, args, state, control, **kwargs):
        error: Exception | None = None
        try:
            if should_write_checkpoint_artifacts(args, state):
                self._save_artifacts(args, state, **kwargs)
        except Exception as exc:
            error = exc
        raise_checkpoint_publication_error(error)
        return control

    def _save_artifacts(self, args: Any, state: Any, **kwargs: Any) -> None:
        raise NotImplementedError


class VLACheckpointMetadataCallback(CheckpointSaveCallback):
    """Publish caller-provided VLA sidecar payloads after each Trainer save."""

    def __init__(
        self,
        *,
        metadata_payload: dict[str, Any],
        manifest_payload: dict[str, Any],
        normalization_payload: dict[str, Any] | None = None,
        policy_tokenizer_path: str | os.PathLike[str] | None = None,
        model: Any = None,
    ):
        self.metadata_payload = metadata_payload
        self.manifest_payload = manifest_payload
        self.normalization_payload = normalization_payload
        self.policy_tokenizer_path = policy_tokenizer_path
        self.model = model

    def _save_artifacts(self, args: Any, state: Any, **kwargs: Any) -> None:
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        model = kwargs.get("model") or self.model
        ensure_checkpoint_config(checkpoint_dir, model)
        if model is not None:
            core = getattr(model, "module", model)
            processor = getattr(core, "understander_processor", None)
            if processor is not None:
                processor.save_pretrained(checkpoint_dir)
        save_vla_checkpoint_metadata(
            checkpoint_dir,
            metadata_payload=self.metadata_payload,
            manifest_payload={
                **self.manifest_payload,
                "global_step": int(state.global_step),
            },
            normalization_payload=self.normalization_payload,
            policy_tokenizer_path=self.policy_tokenizer_path,
        )


class CheckpointArtifactFinalizerCallback(CheckpointSaveCallback):
    """Strict policy validation after every periodic checkpoint writer has run."""

    def _save_artifacts(self, args: Any, state: Any, **kwargs: Any) -> None:
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        dcp_weights = checkpoint_dir / "pytorch_model_fsdp_0"
        consistency_marker = checkpoint_dir / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
        ds_tag = checkpoint_dir / f"global_step{state.global_step}"
        if ds_tag.is_dir() and getattr(args, "save_on_each_node", False):
            world_size = int(getattr(args, "world_size", _distributed_world_size()))
            local_world_size = _node_local_world_size()
            if local_world_size is None or local_world_size <= 0 or world_size % local_world_size:
                raise ValueError("Invalid node-local DeepSpeed process topology")
            process_index = getattr(args, "process_index", None)
            local_process_index = getattr(args, "local_process_index", None)
            local_ranks = None
            if process_index is not None and local_process_index is not None:
                first_rank = int(process_index) - int(local_process_index)
                if first_rank < 0 or first_rank % local_world_size:
                    raise ValueError("Invalid node-local DeepSpeed process topology")
                local_ranks = tuple(range(first_rank, first_rank + local_world_size))
            validate_policy_checkpoint_node_local_save_candidate(
                checkpoint_dir,
                expected_global_step=int(state.global_step),
                expected_world_size=world_size,
                expected_local_world_size=local_world_size,
                deepspeed_local_ranks=local_ranks,
            )
        elif dcp_weights.is_dir() and consistency_marker.is_file():
            make_dcp_metadata_portable(checkpoint_dir)
            world_size = _distributed_world_size()
            validator = (
                validate_policy_checkpoint_sync_candidate
                if (dcp_weights / ".metadata").is_file()
                else validate_policy_checkpoint_node_local_save_candidate
            )
            validator(
                checkpoint_dir,
                expected_global_step=int(state.global_step),
                expected_world_size=int(world_size),
                expected_local_world_size=_node_local_world_size(),
            )
        else:
            ensure_deepspeed_latest_record(checkpoint_dir, expected_global_step=int(state.global_step))
            finalize_policy_checkpoint(
                checkpoint_dir,
                expected_global_step=int(state.global_step),
                expected_world_size=int(getattr(args, "world_size", _distributed_world_size())),
                require_trainer_state=True,
                purpose="resume",
            )


def append_checkpoint_artifact_finalizer(trainer):
    """Append exactly one finalizer and verify it is last in callback order."""

    callbacks = trainer.callback_handler.callbacks
    if any(isinstance(callback, CheckpointArtifactFinalizerCallback) for callback in callbacks):
        raise RuntimeError("Checkpoint artifact finalizer is already registered")
    finalizer = CheckpointArtifactFinalizerCallback()
    trainer.add_callback(finalizer)
    if trainer.callback_handler.callbacks[-1] is not finalizer:
        raise RuntimeError("Checkpoint artifact finalizer must be the last Trainer callback")
    return finalizer


def _is_fsdp_wrapped_model(model) -> bool:
    from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel

    # The root may be the only FSDP wrapper; unwrapping it loses sharding identity.
    return any(isinstance(module, (FullyShardedDataParallel, FSDPModule)) for module in model.modules())


def _is_deepspeed_training(args: Any, model: Any) -> bool:
    if bool(getattr(args, "deepspeed", None)):
        return True
    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        cls = type(current)
        if cls.__name__ == "DeepSpeedEngine" or cls.__module__.startswith("deepspeed."):
            return True
        current = getattr(current, "module", None)
    return False


class DDPCheckpointConsistencyCallback(CheckpointSaveCallback):
    """Reject rank-divergent DDP parameters before checkpoint publication."""

    MARKER_FILENAME = CHECKPOINT_CONSISTENCY_MARKER_FILENAME

    def __init__(self, *, enabled_env: str = "ENACTIVE_VALIDATE_DDP_CHECKPOINT"):
        self.enabled_env = enabled_env
        self.step_interval = max(
            0,
            int(os.environ.get("ENACTIVE_VALIDATE_DDP_EVERY_STEPS", "0") or 0),
        )
        self.detail_topk = max(
            0,
            int(os.environ.get("ENACTIVE_DDP_CHECKSUM_DETAIL_TOPK", "25") or 0),
        )
        self._fsdp_skip_logged = False
        self._deepspeed_skip_logged = False

    def _enabled(self) -> bool:
        raw = os.environ.get(self.enabled_env, "1").strip().lower()
        return raw not in ("0", "false", "no", "off")

    def _marker_path(self, args, state) -> Path:
        return Path(args.output_dir) / f"checkpoint-{state.global_step}" / self.MARKER_FILENAME

    def _write_marker(self, args, state) -> None:
        marker_path = self._marker_path(args, state)
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        payload = {
            "schema": CHECKPOINT_CONSISTENCY_MARKER_SCHEMA,
            "version": CHECKPOINT_CONSISTENCY_MARKER_VERSION,
            "global_step": int(state.global_step),
            "world_size": int(world_size),
        }
        assert_brand_neutral_checkpoint_payload(payload, artifact_name=self.MARKER_FILENAME)
        write_checkpoint_json(marker_path, payload)

    def _remove_marker(self, args, state) -> None:
        try:
            self._marker_path(args, state).unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _model_checksum(model) -> torch.Tensor:
        core = getattr(model, "module", model)
        device = next(core.parameters()).device
        checksum = torch.zeros(2, dtype=torch.float64, device=device)
        with torch.no_grad():
            for param in core.parameters():
                data = param.detach().float()
                checksum[0] += data.sum(dtype=torch.float64)
                checksum[1] += data.square().sum(dtype=torch.float64)
        return checksum

    @staticmethod
    def _tensor_checksum(param: torch.Tensor) -> torch.Tensor:
        data = param.detach().float()
        checksum = torch.empty(2, dtype=torch.float64, device=data.device)
        checksum[0] = data.sum(dtype=torch.float64)
        checksum[1] = data.square().sum(dtype=torch.float64)
        return checksum

    def _parameter_checksum_diff_summary(self, model) -> str:
        if self.detail_topk <= 0:
            return ""
        core = getattr(model, "module", model)
        world_size = torch.distributed.get_world_size()
        diffs: list[tuple[float, str, list[float]]] = []
        for name, param in core.named_parameters():
            local = self._tensor_checksum(param)
            gathered = [torch.zeros_like(local) for _ in range(world_size)]
            torch.distributed.all_gather(gathered, local)
            stacked = torch.stack(gathered)
            ref = stacked[0:1]
            if torch.allclose(stacked, ref, rtol=1e-5, atol=1e-3):
                continue
            rank_diffs = (stacked - ref).abs().amax(dim=1).detach().cpu().tolist()
            diffs.append((float(max(rank_diffs)), name, rank_diffs))
        diffs.sort(key=lambda item: item[0], reverse=True)
        if not diffs:
            return ""
        lines = [
            f"{name}: max_diff={max_diff:.6g}, per_rank={rank_diffs}"
            for max_diff, name, rank_diffs in diffs[: self.detail_topk]
        ]
        return " Top divergent parameters: " + " | ".join(lines)

    def _check_model_consistency(self, args, state, model) -> bool:
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return True
        if _is_deepspeed_training(args, model):
            if not self._deepspeed_skip_logged and torch.distributed.get_rank() == 0:
                logger.info(
                    "DDP checkpoint consistency check skipped for DeepSpeed-managed parameters."
                )
                self._deepspeed_skip_logged = True
            return False
        if _is_fsdp_wrapped_model(model):
            if not self._fsdp_skip_logged and torch.distributed.get_rank() == 0:
                logger.info(
                    "DDP checkpoint consistency check skipped for FSDP-sharded parameters."
                )
                self._fsdp_skip_logged = True
            return True
        local = self._model_checksum(model)
        gathered = [
            torch.zeros_like(local)
            for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(gathered, local)
        stacked = torch.stack(gathered)
        ref = stacked[0:1]
        if torch.allclose(stacked, ref, rtol=1e-5, atol=1e-3):
            return True
        self._remove_marker(args, state)
        diffs = (stacked - ref).abs().amax(dim=1).detach().cpu().tolist()
        detail = self._parameter_checksum_diff_summary(model)
        raise RuntimeError(
            "DDP checkpoint consistency check failed before saving "
            f"checkpoint-{state.global_step}: per-rank checksum diffs={diffs}. "
            f"Do not resume from this checkpoint; ranks have diverged.{detail}"
        )

    def validate_model_consistency(self, args: Any, state: Any, model: Any) -> bool:
        if not self._enabled():
            return False
        return self._check_model_consistency(args, state, model)

    def on_step_end(self, args, state, control, **kwargs):
        if self.step_interval <= 0 or int(state.global_step) <= 0:
            return control
        if int(state.global_step) % self.step_interval != 0:
            return control
        model = kwargs.get("model")
        if model is None:
            return control
        self.validate_model_consistency(args, state, model)
        if state.is_world_process_zero:
            logger.info("DDP parameter checksum consistent at step %s", state.global_step)
        return control

    def on_save(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return control
        if self.validate_model_consistency(args, state, model):
            return super().on_save(args, state, control, **kwargs)
        return control

    def _save_artifacts(self, args: Any, state: Any, **kwargs: Any) -> None:
        self._write_marker(args, state)


__all__ = [
    "CheckpointSaveCallback",
    "CheckpointArtifactFinalizerCallback",
    "DDPCheckpointConsistencyCallback",
    "VLACheckpointMetadataCallback",
    "append_checkpoint_artifact_finalizer",
    "ensure_checkpoint_config",
    "make_dcp_metadata_portable",
    "should_write_checkpoint_artifacts",
]
