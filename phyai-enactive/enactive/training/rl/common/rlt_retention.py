"""Bound completed local snapshots while preserving recovery and audit evidence."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from datetime import datetime, timezone


def prune_checkpoints(root: Path, *, keep_last: int = 0) -> list[str]:
    """Run only after a new three-worker snapshot was atomically committed.

    Keep round zero, the latest N complete regular snapshots, candidates, and
    unknown/incomplete directories. Never follow a symlink for deletion.
    Journals, measurements and videos are outside these snapshot directories.
    """
    if type(keep_last) is not int or keep_last < 0:
        raise ValueError("checkpoint_keep_last must be a nonnegative integer")
    if not keep_last:
        return []
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Refusing checkpoint retention through a symlink")
    complete = sorted(
        (
            p
            for p in root.iterdir()
            if re.fullmatch(r"round-\d{6,}", p.name)
            and p.name != "round-000000"
            and p.is_dir()
            and not p.is_symlink()
            and (p / "complete").is_file()
            and (p / "complete").read_text() == "three-worker-rlt-v2\n"
        ),
        key=lambda p: int(p.name.removeprefix("round-")),
    )
    removed = []
    for path in complete[:-keep_last]:
        # Preserve a small receipt before removing this run's redundant state.
        with (root.parent / "checkpoint-retention.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "time_utc": datetime.now(timezone.utc).isoformat(),
                        "removed": path.name,
                        "keep_last": keep_last,
                        "retained": [p.name for p in complete[-keep_last:]],
                    }
                )
                + "\n"
            )
        shutil.rmtree(path)
        removed.append(path.name)
    return removed
