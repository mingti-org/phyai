# -*- coding: utf-8 -*-
"""VQA builder for LM-only co-training samples.

The builder reads LLaVA-style JSON/JSONL manifests and emits language-only
samples. The collator supplies masked action tensors when the composed batch
contract requires them.
"""

from __future__ import annotations

import array
import fnmatch
import hashlib
import json
import mmap
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import ConcatDataset, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import BatchFeature

from enactive.core.common.file_lock import FileLock
from enactive.core.common.decoded_images import DecodedImageSequence
from enactive.core.common.understander_image_resolution import resolve_understander_image_size
from enactive.data.common.metadata import _positive_int_or_none
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    FiniteMixtureDataset,
    normalize_sampling_mode,
    source_sample_fraction,
)
from enactive.data.common.result import VLADataBuildResult
from enactive.data.adapters import VQA_CONFIG_ALLOWED_FIELDS

logger = logging.getLogger(__name__)


_DEFAULT_JSON_PATTERNS = ("**/*.json", "**/*.jsonl")
_IMAGE_KEYS = ("image", "images", "image_path", "image_paths", "img", "img_path")
_ANSWER_KEYS = ("assistant_response", "vqa_answer", "answer", "response", "target", "target_text")
_QUESTION_KEYS = ("instruction", "question", "prompt", "query", "text")
_DEFAULT_MAX_QUESTION_CHARS = 8192
_DEFAULT_MAX_ANSWER_CHARS = 32768
_DEFAULT_MAX_TEXT_CHARS = 32768
_DEFAULT_MAX_TEXT_RETRIES = 32


@dataclass(frozen=True)
class _ManifestIndex:
    path: Path
    manifest_format: str
    offsets: array.array


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _positive_int(value: Any, name: str, default: int | None = None) -> int:
    if value is None:
        if default is None:
            raise ValueError(f"{name} must be a positive integer")
        return int(default)
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {parsed}")
    return parsed


def _positive_int_default(value: Any, *, default: int) -> int:
    parsed = _positive_int_or_none(value)
    return int(default) if parsed is None else int(parsed)


def _cache_key(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:24]


def _detect_manifest_format(path: Path) -> str:
    if path.suffix.lower() == ".jsonl":
        return "jsonl"
    with path.open("rb") as f:
        while True:
            b = f.read(1)
            if not b:
                raise ValueError(f"Empty VQA manifest: {path}")
            if b in b" \t\r\n":
                continue
            if b == b"[":
                return "json_array"
            if b == b"{":
                return "jsonl"
            raise ValueError(f"Unsupported VQA manifest format at first byte {b!r}: {path}")


def _scan_jsonl_offsets(path: Path) -> array.array:
    offsets = array.array("Q")
    with path.open("rb") as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if line.strip():
                offsets.append(offset)
    return offsets


def _scan_json_array_offsets(path: Path) -> array.array:
    """Index top-level objects, skipping whole JSON strings including escaped quotes."""
    offsets = array.array("Q")
    depth = 0
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for token in re.finditer(rb'"[^"\\]*(?:\\.[^"\\]*)*"|[][{}]', data):
            start = token.start()
            char = data[start]
            if char == ord('"'):
                continue
            if char == ord("{") and depth == 1:
                offsets.append(start)
            depth += 1 if char in b"[{" else -1
    return offsets


def _load_offsets(path: Path, count: int, offsets_path: Path) -> array.array:
    offsets = array.array("Q")
    with offsets_path.open("rb") as f:
        offsets.fromfile(f, count)
    if len(offsets) != count:
        raise ValueError(f"VQA offset cache is truncated: {offsets_path}")
    return offsets


def _load_or_build_index(path: Path, cache_dir: Path) -> _ManifestIndex:
    stat = path.stat()
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(path)
    meta_path = cache_dir / f"{key}.json"
    offsets_path = cache_dir / f"{key}.u64"

    def _load_cached() -> _ManifestIndex | None:
        if not (meta_path.exists() and offsets_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("path") == str(path.resolve())
                and int(meta.get("size", -1)) == int(stat.st_size)
                and int(meta.get("mtime_ns", -1)) == int(stat.st_mtime_ns)
                and (meta.get("format") == "jsonl" or meta.get("index_version") == 2)
            ):
                manifest_format = str(meta["format"])
                offsets = _load_offsets(path, int(meta["count"]), offsets_path)
                return _ManifestIndex(path=path, manifest_format=manifest_format, offsets=offsets)
        except Exception as exc:
            logger.warning("Ignoring stale VQA offset cache %s: %s", meta_path, exc)
        return None

    cached = _load_cached()
    if cached is not None:
        return cached

    lock_path = cache_dir / f"{key}.lock"
    with FileLock(lock_path):
        cached = _load_cached()
        if cached is not None:
            return cached

        logger.info("Building VQA offset cache: %s", path)
        manifest_format = _detect_manifest_format(path)
        if manifest_format == "jsonl":
            offsets = _scan_jsonl_offsets(path)
        else:
            offsets = _scan_json_array_offsets(path)
        if len(offsets) == 0:
            raise ValueError(f"VQA manifest contains no samples: {path}")

        tmp_offsets_path = offsets_path.with_name(f"{offsets_path.name}.{os.getpid()}.tmp")
        tmp_meta_path = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
        with tmp_offsets_path.open("wb") as f:
            offsets.tofile(f)
        meta = {
            "index_version": 2,
            "path": str(path.resolve()),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "format": manifest_format,
            "count": int(len(offsets)),
        }
        os.replace(tmp_offsets_path, offsets_path)
        tmp_meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta_path, meta_path)
        logger.info("Saved VQA offset cache: %s (samples=%d)", path, len(offsets))
        return _ManifestIndex(path=path, manifest_format=manifest_format, offsets=offsets)


def _read_record(index: _ManifestIndex, item_index: int) -> dict[str, Any]:
    offset = index.offsets[item_index]
    with index.path.open("rb") as handle:
        handle.seek(offset)
        if index.manifest_format == "jsonl":
            return json.loads(handle.readline())
        if item_index + 1 < len(index.offsets):
            payload = handle.read(index.offsets[item_index + 1] - offset).rstrip().removesuffix(b",")
        else:
            payload = handle.read().rstrip().removesuffix(b"]")
    return json.loads(payload)


def _clean_vqa_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = "\n".join(_clean_vqa_text(v) for v in value)
    elif isinstance(value, dict):
        return _clean_vqa_text(value.get("text", value.get("value", value.get("content", ""))))
    text = str(value).replace("<image>", " ")
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _role_name(turn: dict[str, Any]) -> str:
    role = turn.get("from", turn.get("role", turn.get("speaker", "")))
    role = str(role).strip().lower()
    aliases = {
        "human": "user",
        "user": "user",
        "question": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "answer": "assistant",
    }
    return aliases.get(role, role)


def _extract_text_pair(record: dict[str, Any]) -> tuple[str, str]:
    conversations = record.get("conversations", record.get("conversation", record.get("messages")))
    user_turns: list[str] = []
    assistant_turns: list[str] = []
    if isinstance(conversations, list):
        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            text = _clean_vqa_text(turn.get("value", turn.get("content", turn.get("text", ""))))
            if not text:
                continue
            role = _role_name(turn)
            if role == "assistant":
                assistant_turns.append(text)
            elif role == "user":
                user_turns.append(text)

    question = ""
    for key in _QUESTION_KEYS:
        if record.get(key) is not None:
            question = _clean_vqa_text(record[key])
            if question:
                break
    if not question and user_turns:
        question = "\n".join(user_turns)

    answer = ""
    for key in _ANSWER_KEYS:
        if record.get(key) is not None:
            answer = _clean_vqa_text(record[key])
            if answer:
                break
    if not answer and assistant_turns:
        answer = "\n\n".join(assistant_turns)
    return question, answer


def _image_values(record: dict[str, Any]) -> list[str]:
    value = None
    for key in _IMAGE_KEYS:
        if record.get(key) is not None:
            value = record[key]
            break
    if value is None:
        return []
    if isinstance(value, dict):
        items = list(value.values())
    else:
        items = _as_list(value)
    return [str(item) for item in items if item is not None and str(item).strip()]


def _unique_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    result = []
    seen = set()
    for path in paths:
        expanded = path.expanduser()
        key = str(expanded)
        if key not in seen:
            result.append(expanded)
            seen.add(key)
    return tuple(result)


def _resolve_image_path(image_ref: str, roots: tuple[Path, ...]) -> Path | None:
    ref = Path(image_ref).expanduser()
    if ref.is_absolute():
        return ref if ref.exists() else None
    for root in roots:
        candidate = root / image_ref
        if candidate.exists():
            return candidate
    return None


def _black_image_tensor(height: int, width: int) -> torch.Tensor:
    return torch.zeros(3, int(height), int(width), dtype=torch.uint8)


def _load_image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        arr = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _pad_frames(frames: list[torch.Tensor], target_frames: int) -> list[torch.Tensor]:
    if not frames:
        raise ValueError("Cannot pad empty VQA frame list")
    if len(frames) > target_frames:
        frames = frames[:target_frames]
    if len(frames) < target_frames:
        pad = [frames[0]] * (target_frames - len(frames))
        frames = pad + frames
    return frames


class VQAManifestDataset(Dataset):
    """Map-style dataset backed by one JSON/JSONL VQA manifest."""

    def __init__(
        self,
        *,
        index: _ManifestIndex,
        image_roots: tuple[Path, ...],
        understander_frames: int,
        generator_frames: int,
        understander_image_size: tuple[int, int],
        max_images: int,
        allow_missing_images: bool = False,
        max_question_chars: int | None = None,
        max_answer_chars: int | None = None,
        max_text_chars: int | None = None,
        max_text_retries: int = _DEFAULT_MAX_TEXT_RETRIES,
        name: str | None = None,
    ) -> None:
        self.index = index
        self.image_roots = image_roots
        self.understander_frames = int(understander_frames)
        self.generator_frames = int(generator_frames)
        self.understander_height = int(understander_image_size[0])
        self.understander_width = int(understander_image_size[1])
        self.max_images = int(max_images)
        self.allow_missing_images = bool(allow_missing_images)
        self.max_question_chars = _positive_int_or_none(max_question_chars)
        self.max_answer_chars = _positive_int_or_none(max_answer_chars)
        self.max_text_chars = _positive_int_or_none(max_text_chars)
        self.max_text_retries = max(0, int(max_text_retries))
        self._text_skip_warn_count = 0
        self.name = name or index.path.name

    def __len__(self) -> int:
        return len(self.index.offsets)

    def _load_record_images(self, record: dict[str, Any]) -> tuple[list[torch.Tensor], int, list[str]]:
        refs = _image_values(record)[: self.max_images]
        frames: list[torch.Tensor] = []
        resolved_refs: list[str] = []
        for ref in refs:
            path = _resolve_image_path(ref, self.image_roots)
            if path is None:
                if not self.allow_missing_images:
                    roots = ", ".join(str(root) for root in self.image_roots[:6])
                    raise FileNotFoundError(
                        f"VQA image not found: {ref!r}. Configure image_roots or set allow_missing_images=true. "
                        f"searched={roots}"
                    )
                frames.append(_black_image_tensor(self.understander_height, self.understander_width))
                resolved_refs.append(ref)
                continue
            frames.append(_load_image_tensor(path))
            resolved_refs.append(str(path))

        if not frames:
            if not self.allow_missing_images:
                raise ValueError(f"VQA record has no image field in {self.index.path}")
            frames.append(_black_image_tensor(self.understander_height, self.understander_width))
        prompt_image_count = max(1, min(len(frames), self.understander_frames))
        return _pad_frames(frames, self.understander_frames), prompt_image_count, resolved_refs

    def _text_reject_reason(self, question: str, answer: str) -> str | None:
        if not question:
            return "missing_question"
        if not answer:
            return "missing_answer"
        question_chars = len(question)
        answer_chars = len(answer)
        total_chars = question_chars + answer_chars
        if self.max_question_chars and question_chars > self.max_question_chars:
            return f"question_chars>{self.max_question_chars}"
        if self.max_answer_chars and answer_chars > self.max_answer_chars:
            return f"answer_chars>{self.max_answer_chars}"
        if self.max_text_chars and total_chars > self.max_text_chars:
            return f"text_chars>{self.max_text_chars}"
        return None

    def _warn_text_skip(self, record_index: int, reason: str, question: str, answer: str) -> None:
        self._text_skip_warn_count += 1
        count = self._text_skip_warn_count
        should_log = count <= 8 or (count & (count - 1) == 0)
        if not should_log:
            return
        logger.warning(
            "Skipping VQA sample with invalid/overlong text: %s:%s reason=%s "
            "question_chars=%s answer_chars=%s skipped=%s",
            self.index.path,
            record_index,
            reason,
            len(question),
            len(answer),
            count,
        )

    def _retry_index(self, base_index: int, attempt: int) -> int:
        if attempt <= 0:
            return int(base_index) % len(self)
        # Deterministic prime stride keeps workers reproducible while avoiding
        # repeatedly returning the same bad record after a rejection.
        return int(base_index + attempt * 104729) % len(self)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_index = int(index) % len(self)
        last_reason = ""
        question = ""
        answer = ""
        record: dict[str, Any] | None = None
        for attempt in range(self.max_text_retries + 1):
            candidate_index = self._retry_index(record_index, attempt)
            candidate_record = _read_record(self.index, candidate_index)
            candidate_question, candidate_answer = _extract_text_pair(candidate_record)
            reason = self._text_reject_reason(candidate_question, candidate_answer)
            if reason is None:
                record_index = candidate_index
                record = candidate_record
                question = candidate_question
                answer = candidate_answer
                break
            last_reason = reason
            self._warn_text_skip(candidate_index, reason, candidate_question, candidate_answer)
        if record is None:
            raise ValueError(
                f"Could not find a valid VQA text sample after {self.max_text_retries + 1} "
                f"attempts starting at {self.index.path}:{int(index) % len(self)}; "
                f"last_reason={last_reason}"
            )

        understander_frames, prompt_image_count, resolved_images = self._load_record_images(record)
        generator_frames = _pad_frames(list(understander_frames), self.generator_frames)

        world_state = torch.zeros(4, dtype=torch.float32)
        sample_meta = {
            "source": "vqa",
            "manifest": str(self.index.path),
            "manifest_index": int(record_index),
            "dataset_name": self.name,
            "vqa_image_count": int(prompt_image_count),
            "question_chars": int(len(question)),
            "answer_chars": int(len(answer)),
        }
        if resolved_images:
            sample_meta["images"] = resolved_images

        return {
            "instruction": question,
            "assistant_response": answer,
            "vqa_answer": answer,
            "lm_only": True,
            "force_image_prompt": True,
            "vqa_prompt_image_count": int(prompt_image_count),
            "generator_images": DecodedImageSequence(
                tuple(generator_frames), (self.understander_height, self.understander_width), "bicubic"
            ),
            "understander_images": DecodedImageSequence(
                tuple(understander_frames), (self.understander_height, self.understander_width), "bicubic"
            ),
            "world_state_m": BatchFeature(
                {
                    "generator_state": world_state,
                    "understander_state": world_state.clone(),
                }
            ),
            "sample_meta": sample_meta,
        }


def _discover_manifest_paths(entry: dict[str, Any]) -> list[Path]:
    raw_path = entry.get("path")
    if raw_path is None:
        raise ValueError(f"VQA entry requires 'path': {entry}")
    path = Path(str(raw_path)).expanduser()
    if path.is_file():
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"VQA path does not exist: {path}")
    patterns = _as_list(entry.get("include")) or list(_DEFAULT_JSON_PATTERNS)
    excludes = [str(item) for item in _as_list(entry.get("exclude"))]
    manifests: list[Path] = []
    for pattern in patterns:
        for candidate in path.glob(str(pattern)):
            if not candidate.is_file():
                continue
            rel = str(candidate.relative_to(path))
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(candidate.name, pat) for pat in excludes):
                continue
            if candidate.suffix.lower() in {".json", ".jsonl"}:
                manifests.append(candidate)
    return sorted(set(manifests))


def _entry_image_roots(entry: dict[str, Any], top_cfg: dict[str, Any], manifest_path: Path) -> tuple[Path, ...]:
    roots: list[Path] = []
    for value in _as_list(entry.get("image_roots")) + _as_list(top_cfg.get("image_roots")):
        roots.append(Path(str(value)))
    entry_path = Path(str(entry.get("path"))).expanduser()
    if entry_path.exists():
        roots.append(entry_path if entry_path.is_dir() else entry_path.parent)
    roots.extend([manifest_path.parent, manifest_path.parent.parent, Path.cwd()])
    return _unique_paths(roots)


def _vqa_top_config(config: dict[str, Any]) -> dict[str, Any]:
    nested = config.get("vqa")
    if nested is not None and not isinstance(nested, dict):
        raise TypeError(f"vqa must be a mapping, got {type(nested).__name__}")
    nested = nested or {}
    unknown = sorted(set(nested) - VQA_CONFIG_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"vqa contains unsupported field(s): {unknown}")
    return nested


def _index_cache_dir(config: dict[str, Any]) -> Path:
    raw = (
        config.get("index_cache_dir")
        or os.environ.get("ENACTIVE_VQA_INDEX_CACHE")
        or "output/cache/vqa"
    )
    return Path(str(raw)).expanduser()


def build_vqa_data(
    *,
    config: dict,
    data_args=None,
    training_args=None,
    world_size: int = 1,
    rank: int = 0,
    is_main_process: bool = True,
) -> VLADataBuildResult:
    top = _vqa_top_config(config)
    cache_dir = _index_cache_dir(top)
    image_size = resolve_understander_image_size(config.get("understander_image_resolution"))
    understander_frames = _positive_int(
        getattr(data_args, "understander_memory_size", None),
        "Resolved understander image count",
        default=1,
    )
    generator_frames = _positive_int(
        getattr(data_args, "memory_size", None),
        "Resolved generator image count",
        default=understander_frames,
    )
    max_images = _positive_int(top.get("max_images"), "vqa.max_images", default=1)
    max_images = min(max_images, understander_frames)
    allow_missing_images = _as_bool(top.get("allow_missing_images"), default=False)
    max_question_chars = _positive_int_default(
        top.get("max_question_chars"),
        default=_DEFAULT_MAX_QUESTION_CHARS,
    )
    max_answer_chars = _positive_int_default(
        top.get("max_answer_chars"),
        default=_DEFAULT_MAX_ANSWER_CHARS,
    )
    max_text_chars = _positive_int_default(
        top.get("max_text_chars"),
        default=_DEFAULT_MAX_TEXT_CHARS,
    )
    max_text_retries = _positive_int_default(
        top.get("max_text_retries"),
        default=_DEFAULT_MAX_TEXT_RETRIES,
    )

    components: list[tuple[Dataset, str]] = []
    seed = int(config.get("seed", getattr(training_args, "seed", 42)))
    for entry_index, entry in enumerate(config.get("datasets", [])):
        manifests = _discover_manifest_paths(entry)
        if not manifests:
            raise ValueError(f"VQA entry found no JSON/JSONL manifests: {entry}")
        entry_datasets: list[tuple[Dataset, str]] = []
        for manifest in manifests:
            index = _load_or_build_index(manifest, cache_dir)
            dataset = VQAManifestDataset(
                index=index,
                image_roots=_entry_image_roots(entry, top, manifest),
                understander_frames=understander_frames,
                generator_frames=generator_frames,
                understander_image_size=image_size,
                max_images=max_images,
                allow_missing_images=allow_missing_images,
                max_question_chars=max_question_chars,
                max_answer_chars=max_answer_chars,
                max_text_chars=max_text_chars,
                max_text_retries=max_text_retries,
                name=str(entry.get("name") or manifest.stem),
            )
            if len(dataset) > 0:
                entry_datasets.append((dataset, f"vqa:{manifest}"))
        if not entry_datasets:
            raise ValueError(f"VQA entry contains no indexed samples: {entry}")
        entry_dataset = (
            entry_datasets[0][0]
            if len(entry_datasets) == 1
            else ConcatDataset([dataset for dataset, _ in entry_datasets])
        )
        sample_fraction = source_sample_fraction(entry)
        if sample_fraction < 1.0:
            entry_dataset = DeterministicFractionDataset(
                entry_dataset,
                sample_fraction=sample_fraction,
                seed=seed + entry_index,
            )
        components.append(
            (
                entry_dataset,
                f"vqa:{entry.get('path')}",
            )
        )

    if not components:
        raise ValueError("VQA config produced no train components")

    train_dataset = FiniteMixtureDataset(
        components,
        seed=seed,
        sampling_mode=normalize_sampling_mode(config.get("sampling")),
    )

    if is_main_process:
        logger.info(
            "✓ VQA Dataset created: %s; image=%sx%s, und_frames=%s, gen_frames=%s, max_images=%s",
            train_dataset.component_summary(),
            image_size[0],
            image_size[1],
            understander_frames,
            generator_frames,
            max_images,
        )

    return VLADataBuildResult(
        data_kind="vqa",
        train_dataset=train_dataset,
        eval_dataset=None,
        norm_stats=None,
        train_sampler=DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
        ),
    )
