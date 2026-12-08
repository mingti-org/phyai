from __future__ import annotations

from pathlib import Path

from enactive.core.checkpoint.schema import POLICY_TOKENIZER_FILENAME


def checkpoint_policy_text_tokenizer(checkpoint: str | Path) -> Path | None:
    """Return the checkpoint-owned policy text tokenizer when present."""

    checkpoint_path = Path(checkpoint).expanduser()
    if checkpoint_path.is_file():
        checkpoint_path = checkpoint_path.parent
    archived = checkpoint_path / POLICY_TOKENIZER_FILENAME
    if archived.is_file() and archived.stat().st_size > 0:
        return archived
    return None


__all__ = ["checkpoint_policy_text_tokenizer"]
