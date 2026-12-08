from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import TextIO


_DEVNULL_HANDLE: TextIO | None = None
_VIDEO_METADATA_WARNING = "Asked to sample `fps` frames per second"


class _DropVideoMetadataWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return _VIDEO_METADATA_WARNING not in record.getMessage()


def get_rank(default: int = 0) -> int:
    for key in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        value = os.environ.get(key)
        if value is not None and value != "":
            try:
                return int(value)
            except ValueError:
                return default
    return default


def is_rank0() -> bool:
    return get_rank() == 0


def rank0_print(*args, **kwargs) -> None:
    if is_rank0():
        print(*args, **kwargs)


def configure_training_process_logging(rank: int | None = None) -> None:
    """Reduce distributed training log noise.

    Non-zero ranks keep stderr open for tracebacks/errors but send ordinary
    stdout prints to /dev/null. This keeps tmux readable without hiding crashes.
    """

    global _DEVNULL_HANDLE
    rank = get_rank() if rank is None else int(rank)

    # This transformers warning is emitted from every dataloader/rank when
    # video metadata is absent. It is not actionable for the current datasets.
    warnings.filterwarnings(
        "ignore",
        message=r"Asked to sample `fps` frames per second.*",
    )

    logging.getLogger().addFilter(_DropVideoMetadataWarning())
    for logger_name in (
        "transformers",
        "transformers.video_utils",
        "transformers.image_processing_utils",
    ):
        logging.getLogger(logger_name).addFilter(_DropVideoMetadataWarning())

    try:
        from transformers.utils import logging as hf_logging

        if rank == 0:
            hf_logging.set_verbosity_warning()
        else:
            hf_logging.set_verbosity_error()
    except Exception:
        pass

    if rank != 0:
        logging.getLogger().setLevel(logging.ERROR)
        if _DEVNULL_HANDLE is None or _DEVNULL_HANDLE.closed:
            _DEVNULL_HANDLE = open(os.devnull, "w", encoding="utf-8")
        sys.stdout = _DEVNULL_HANDLE
