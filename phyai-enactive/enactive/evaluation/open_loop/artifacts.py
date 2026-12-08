from __future__ import annotations

from pathlib import Path
import re


DETAILED_METRICS_FILENAME = "inference_metrics_detailed.txt"
JOINT_METRICS_FILENAME = "open_loop_metrics.json"
EVAL_INDICES_FILENAME = "eval_indices.json"
_GENERATED_SAMPLE_OR_SHARD = re.compile(
    r"partial_[0-9]+\.json|sample_[0-9]{4,}\.png|sample_[0-9]{6,}(?:_skeleton)?\.gif"
)


def clear_open_loop_results(output_dir: Path) -> None:
    """Remove prior evaluation artifacts under the caller's output lock."""
    for filename in (DETAILED_METRICS_FILENAME, JOINT_METRICS_FILENAME, EVAL_INDICES_FILENAME):
        (output_dir / filename).unlink(missing_ok=True)
    for path in output_dir.iterdir():
        if _GENERATED_SAMPLE_OR_SHARD.fullmatch(path.name) and not path.is_dir():
            path.unlink(missing_ok=True)
